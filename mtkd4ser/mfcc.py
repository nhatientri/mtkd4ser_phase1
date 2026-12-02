"""
mfcc.py – a small MFCC + CNN classifier: the non-pretrained baseline (CHANGE13).

Selected with --BACKBONE mfcc-cnn. It plugs into models.SERModel the way a Hugging Face
model does: forward(input_values, attention_mask) returns an object with .logits, and its
state_dict is what checkpoints store. Nothing is downloaded; every weight trains from scratch.

  raw 16 kHz audio → 40 MFCCs + Δ + ΔΔ (25 ms window, 10 ms hop), always in fp32
  → per-clip normalisation over the real frames → 4 × (Conv1d → LayerNorm → ReLU → Dropout)
  → mean over the real frames → 4 logits

Padding never changes a clip's logits: features are computed per clip on its unpadded audio,
and padded frames are zeroed before every convolution and left out of the normalisation and
the pooling. LayerNorm (per frame, over channels) is used instead of BatchNorm so that the
statistics don't depend on the other clips in the batch or on their padding.
"""

import contextlib
from types import SimpleNamespace

import torch
import torch.nn as nn
import torchaudio

from .constants import NUM_CLASSES, SAMPLING_RATE

N_MFCC, N_MELS, WIN, HOP = 40, 64, 400, 160


class _ConvBlock(nn.Module):
    def __init__(self, c_in, c_out, kernel, dropout):
        super().__init__()
        self.conv = nn.Conv1d(c_in, c_out, kernel, padding=kernel // 2)
        self.norm = nn.LayerNorm(c_out)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, m):                                          # x (B, C, F), m (B, 1, F)
        x = self.norm(self.conv(x * m).transpose(1, 2)).transpose(1, 2)
        return self.drop(torch.relu(x)) * m


class MFCCClassifier(nn.Module):
    def __init__(self, channels=128, n_blocks=4, kernel=5, dropout=0.1):
        super().__init__()
        self.mfcc = torchaudio.transforms.MFCC(
            SAMPLING_RATE, N_MFCC, melkwargs={"n_fft": WIN, "win_length": WIN, "hop_length": HOP, "n_mels": N_MELS})
        self.deltas = torchaudio.transforms.ComputeDeltas()
        dims = [3 * N_MFCC] + [channels] * n_blocks
        self.blocks = nn.ModuleList(_ConvBlock(a, b, kernel, dropout) for a, b in zip(dims, dims[1:]))
        self.classifier = nn.Linear(channels, NUM_CLASSES)

    def features(self, input_values, lengths):
        """(B, T) padded audio → (B, 3·N_MFCC, F) features and (B, 1, F) frame mask."""
        n_frames = lengths // HOP + 1                                 # torchaudio's centred framing
        feats = input_values.new_zeros(len(lengths), 3 * N_MFCC, int(n_frames.max()))
        no_amp = (torch.autocast("cuda", enabled=False) if input_values.is_cuda else contextlib.nullcontext())
        with no_amp:
            for i, (n, f) in enumerate(zip(lengths.tolist(), n_frames.tolist())):
                c = self.mfcc(input_values[i, :n].float())            # (N_MFCC, f)
                d = self.deltas(c)
                feats[i, :, :f] = torch.cat([c, d, self.deltas(d)])
        mask = (torch.arange(feats.shape[-1], device=feats.device) < n_frames[:, None]).unsqueeze(1)
        return feats, mask.to(feats.dtype)

    def forward(self, input_values, attention_mask=None):
        if attention_mask is None:
            attention_mask = torch.ones_like(input_values, dtype=torch.long)
        x, m = self.features(input_values, attention_mask.sum(dim=1))
        n = m.sum(dim=2, keepdim=True)
        mean = (x * m).sum(dim=2, keepdim=True) / n
        var = (((x - mean) * m) ** 2).sum(dim=2, keepdim=True) / n
        x = (x - mean) / torch.sqrt(var + 1e-5) * m
        for block in self.blocks:
            x = block(x, m)
        pooled = (x * m).sum(dim=2) / m.sum(dim=2)
        return SimpleNamespace(logits=self.classifier(pooled))
