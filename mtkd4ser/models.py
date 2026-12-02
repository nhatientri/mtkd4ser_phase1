"""
models.py – model construction and checkpoint loading.

SERModel wraps any Hugging Face audio-classification backbone and:
  * applies the backbone's own input normalisation (zero-mean / unit-variance over
    the real, un-padded samples) on the GPU, so teachers and students with different
    preprocessing can share one prepared dataset;
  * always passes the attention mask, so padding is ignored by attention and by the
    mean-pooling in the classification head.

Because distillation only matches the 4 output logits, the student can be any size:
  --BACKBONE facebook/wav2vec2-base                  (95M, same as the teachers)
  --BACKBONE facebook/wav2vec2-base --NUM_LAYERS 4   (pretrained, first 4 transformer layers)
  --BACKBONE ntu-spml/distilhubert                   (24M, 2 transformer layers)
  --BACKBONE mfcc-cnn                                (0.3M, MFCC + small CNN from scratch; see mfcc.py)
"""

import os

import torch
import torch.nn as nn
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
from transformers.modeling_outputs import SequenceClassifierOutput

from .checkpoints import load_checkpoint
from .config import FROZEN_PROBE_PREFIX
from .constants import ID2LABEL, LABEL2ID, NUM_CLASSES, SAMPLING_RATE

MFCC_BACKBONE = "mfcc-cnn"


class FrozenSpeechProbe(nn.Module):
    """Pool the real audio frames of a frozen encoder and fit a linear classifier."""

    def __init__(self, encoder, whisper_frontend=None):
        super().__init__()
        self.encoder = encoder.requires_grad_(False).eval()
        self.whisper_frontend = whisper_frontend
        self.classifier = nn.Linear(2 * encoder.config.hidden_size, NUM_CLASSES)

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    @torch.no_grad()
    def _frames(self, waveforms, attention_mask):
        if self.whisper_frontend is None:
            states = self.encoder(waveforms, attention_mask=attention_mask).last_hidden_state
            mask = self.encoder._get_feature_vector_attention_mask(states.shape[1], attention_mask)
            return states, mask

        frontend = self.whisper_frontend
        waveforms = waveforms.masked_fill(~attention_mask.bool(), 0)
        features = frontend(
            waveforms.float().cpu().numpy(), sampling_rate=SAMPLING_RATE, padding="max_length",
            truncation=True, return_tensors="pt",
        ).input_features.to(waveforms.device)
        states = self.encoder(features).last_hidden_state
        # The first convolution preserves length and the second has stride two.
        stride = frontend.hop_length * self.encoder.conv2.stride[0]
        lengths = attention_mask.sum(dim=1)
        positions = torch.arange(states.shape[1], device=states.device) * stride
        return states, positions.unsqueeze(0) < lengths.unsqueeze(1)

    def forward(self, input_values, attention_mask):
        states, mask = self._frames(input_values, attention_mask)
        states = states.float()
        weights = mask.unsqueeze(-1)
        count = weights.sum(dim=1).clamp_min(1)
        mean = states.masked_fill(~weights, 0).sum(dim=1) / count
        centered = (states - mean.unsqueeze(1)).masked_fill(~weights, 0)
        std = (centered.square().sum(dim=1) / count).sqrt()
        logits = self.classifier(torch.cat([mean, std], dim=-1))
        return SequenceClassifierOutput(logits=logits)


class SERModel(nn.Module):
    def __init__(self, hf_model, do_normalize: bool, backbone: str, num_layers: int | None):
        super().__init__()
        self.model = hf_model
        self.do_normalize = do_normalize
        self.backbone = backbone
        self.num_layers = num_layers

    @property
    def model_config(self) -> dict:
        """Everything needed to rebuild this model from a checkpoint."""
        return {"backbone": self.backbone, "num_layers": self.num_layers}

    @staticmethod
    def _normalize(x, mask):
        m = mask.to(x.dtype)
        n = m.sum(dim=1, keepdim=True).clamp_min(1.0)
        mean = (x * m).sum(dim=1, keepdim=True) / n
        var = (((x - mean) * m) ** 2).sum(dim=1, keepdim=True) / n
        return ((x - mean) / torch.sqrt(var + 1e-7)) * m

    def forward(self, input_values, attention_mask):
        if self.do_normalize:
            input_values = self._normalize(input_values, attention_mask)
        return self.model(input_values, attention_mask=attention_mask).logits

    def num_parameters(self, trainable_only=False) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad or not trainable_only)


def build_model(backbone: str, num_layers: int | None = None, device="cpu") -> SERModel:
    if backbone.startswith(FROZEN_PROBE_PREFIX):
        if num_layers:
            raise ValueError("--NUM_LAYERS is unsupported for frozen speech probes")
        from transformers import AutoConfig, AutoModel, WhisperForAudioClassification

        checkpoint = backbone.removeprefix(FROZEN_PROBE_PREFIX)
        config = AutoConfig.from_pretrained(checkpoint)
        if config.model_type == "whisper":
            frontend = AutoFeatureExtractor.from_pretrained(checkpoint)
            model, loading = WhisperForAudioClassification.from_pretrained(
                checkpoint, config=config, output_loading_info=True,
            )
            missing_encoder = [key for key in loading["missing_keys"] if key.startswith("encoder.")]
            if missing_encoder:
                raise ValueError(f"Missing pretrained Whisper encoder weights: {missing_encoder}")
            encoder = model.encoder
            return SERModel(FrozenSpeechProbe(encoder, frontend), False, backbone, None).to(device)
        if config.model_type not in {"wav2vec2", "wavlm", "hubert"}:
            raise ValueError(f"Unsupported frozen speech probe backbone: {config.model_type}")
        encoder = AutoModel.from_pretrained(checkpoint, config=config)
        return SERModel(FrozenSpeechProbe(encoder), _do_normalize(checkpoint), backbone, None).to(device)
    if backbone == MFCC_BACKBONE:
        if num_layers:
            raise ValueError(f"--NUM_LAYERS truncates transformer backbones; it has no meaning for {MFCC_BACKBONE}")
        from .mfcc import MFCCClassifier  # imported here so only MFCC runs need torchaudio
        # the MFCC model normalises its own features, so the waveform is passed through as is
        return SERModel(MFCCClassifier(), False, backbone, None).to(device)
    kwargs = {}
    if num_layers:
        kwargs["num_hidden_layers"] = int(num_layers)
    hf_model = AutoModelForAudioClassification.from_pretrained(
        backbone,
        num_labels=NUM_CLASSES,
        label2id=LABEL2ID,
        id2label=ID2LABEL,
        ignore_mismatched_sizes=True,
        **kwargs,
    )
    # Freeze the CNN feature encoder – standard practice for low-resource SER
    if hasattr(hf_model, "freeze_feature_encoder"):
        hf_model.freeze_feature_encoder()
    model = SERModel(hf_model, _do_normalize(backbone), backbone, num_layers)
    return model.to(device)


def _do_normalize(backbone: str) -> bool:
    try:
        return bool(getattr(AutoFeatureExtractor.from_pretrained(backbone), "do_normalize", True))
    except Exception:
        return True


def load_model_from_checkpoint(path: str, device="cpu", fallback_backbone="facebook/wav2vec2-base",
                               fallback_num_layers: int | None = None) -> tuple[SERModel, dict]:
    """
    Rebuild a model from a checkpoint. New checkpoints store their architecture under
    'model_config'; older ones don't, so fall back to the given backbone.
    """
    if not path or not os.path.isfile(path):
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    ckpt = load_checkpoint(path, device)
    cfg = ckpt.get("model_config") or {"backbone": fallback_backbone, "num_layers": fallback_num_layers}
    model = build_model(cfg["backbone"], cfg.get("num_layers"), device)
    model.model.load_state_dict(ckpt["model_state_dict"])
    return model, ckpt


def load_teacher(path: str, device="cpu", fallback_backbone="facebook/wav2vec2-base") -> SERModel:
    model, _ = load_model_from_checkpoint(path, device, fallback_backbone)
    for p in model.parameters():
        p.requires_grad = False
    model.eval()
    print(f"[teacher] loaded {path} ({model.backbone}, layers={model.num_layers or 'all'})")
    return model
