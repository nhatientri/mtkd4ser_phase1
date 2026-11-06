"""
distill.py – (multi-)teacher distillation loss and routing strategies.

Shapes:  s_logits (B, C)   t_logits (B, K, C)   lang_ids (B,)   weights (B, K)

The KL term is computed PER SAMPLE and weighted PER SAMPLE:

    L_kd = mean_b  sum_k  w[b, k] * T^2 * KL( softmax(t[b,k]/T) || softmax(s[b]/T) )

(The previous version multiplied a batch-averaged KL by a batch-averaged weight, so every
sample was distilled from every teacher in proportion to the batch's language mix –
"language" routing was effectively "uniform" weighted by language frequency.)

Single-teacher KD is the K = 1 case.
"""

import math

import torch
import torch.nn.functional as F

from .constants import LANG_ID_TO_KEY


def kl_per_sample(s_logits, t_logits, temperature):
    """T^2 * KL(teacher || student) for each (sample, teacher). Returns (B, K)."""
    s_log = F.log_softmax(s_logits.float() / temperature, dim=-1).unsqueeze(1)   # (B,1,C)
    t_log = F.log_softmax(t_logits.float() / temperature, dim=-1)                # (B,K,C)
    return (t_log.exp() * (t_log - s_log)).sum(-1) * temperature ** 2


# ---------------------------------------------------------------------------
# Routers – each returns detached weights of shape (B, K) that sum to 1 per row
# ---------------------------------------------------------------------------

class Router:
    name = "base"

    def __init__(self, teacher_langs: list[str]):
        self.teacher_langs = list(teacher_langs)

    def __call__(self, s_logits, t_logits, lang_ids):
        raise NotImplementedError


class UniformRouter(Router):
    name = "uniform"

    def __call__(self, s_logits, t_logits, lang_ids):
        B, K, _ = t_logits.shape
        return torch.full((B, K), 1.0 / K, device=t_logits.device)


class LanguageRouter(Router):
    """Oracle routing: each sample goes to the teacher of its own language (uniform if none)."""
    name = "language"

    def __call__(self, s_logits, t_logits, lang_ids):
        B, K, _ = t_logits.shape
        w = torch.full((B, K), 1.0 / K, device=t_logits.device)
        for col, key in enumerate(self.teacher_langs):
            for lid, lkey in LANG_ID_TO_KEY.items():
                if lkey == key:
                    sel = lang_ids == lid
                    if sel.any():
                        w[sel] = 0.0
                        w[sel, col] = 1.0
        return w


class CosineRouter(Router):
    """Per-sample cosine similarity between student and teacher logits, softmax over teachers / tau."""
    name = "cosine"

    def __init__(self, teacher_langs, tau=0.25):
        super().__init__(teacher_langs)
        self.tau = tau

    def __call__(self, s_logits, t_logits, lang_ids):
        sim = F.cosine_similarity(s_logits.float().unsqueeze(1), t_logits.float(), dim=-1)  # (B,K)
        return F.softmax(sim / self.tau, dim=-1).detach()


class ConfidenceRouter(Router):
    """
    Per-sample teacher confidence = 1 - normalised entropy of the teacher's T=1 prediction
    (in [0, 1]), sharpened with softmax(conf / tau). The old version used T=5-softened
    max-probabilities with tau=1, which gave ~0.51/0.49 weights – effectively uniform.
    """
    name = "confidence"

    def __init__(self, teacher_langs, tau=0.1):
        super().__init__(teacher_langs)
        self.tau = tau

    def __call__(self, s_logits, t_logits, lang_ids):
        p = F.softmax(t_logits.float(), dim=-1)
        ent = -(p * p.clamp_min(1e-12).log()).sum(-1)                  # (B,K)
        conf = 1.0 - ent / math.log(t_logits.shape[-1])
        return F.softmax(conf / self.tau, dim=-1).detach()


def make_router(mode: str, teacher_langs: list[str], cosine_tau=0.25, conf_tau=0.1) -> Router:
    if mode == "uniform":
        return UniformRouter(teacher_langs)
    if mode == "language":
        return LanguageRouter(teacher_langs)
    if mode == "cosine":
        return CosineRouter(teacher_langs, cosine_tau)
    if mode == "confidence":
        return ConfidenceRouter(teacher_langs, conf_tau)
    raise ValueError(f"Unknown routing mode: {mode}")


def distill_loss(s_logits, t_logits, weights, temperature):
    """Per-sample weighted KD loss (scalar)."""
    kl = kl_per_sample(s_logits, t_logits, temperature)    # (B,K)
    return (weights * kl).sum(dim=1).mean()


def kd_objective(s_logits, labels, t_logits, weights, lam, temperature, keep=None, ce_i=None):
    """
    The student's training loss; returns (loss, ce, kd) for logging.
      keep None : (1−λ)·CE + λ·KD, both averaged over the batch (the standard MTKD loss)
      keep (K,) or (B,K) : 0/1 per teacher (--KD_TEACHERS) or per (clip, teacher) (--KD_GATE label). Dropped teachers get router weight 0, and each clip
                  gets (1 − λ·Σ_k w_k)·CE + λ·KD, so a clip with no teacher left is trained exactly
                  as in FT (plain CE) instead of with a down-weighted CE.
      ce_i (B,) : per-clip CE to use instead of CE(s_logits, labels), e.g. the mixed-label CE of --MIXUP.
    """
    if keep is None:
        ce = F.cross_entropy(s_logits, labels) if ce_i is None else ce_i.mean()
        kd = distill_loss(s_logits, t_logits, weights, temperature)
        return (1.0 - lam) * ce + lam * kd, ce, kd
    weights = weights * keep
    if ce_i is None:
        ce_i = F.cross_entropy(s_logits, labels, reduction="none")            # (B,)
    kd = distill_loss(s_logits, t_logits, weights, temperature)               # 0 for clips without a teacher
    loss = ((1.0 - lam * weights.sum(dim=1)) * ce_i).mean() + lam * kd
    return loss, ce_i.mean(), kd


def label_or_teacher_ce(s_logits, labels, t_logits, weights, target: str = "soft"):
    """
    Per-clip CE (B,) for a batch that may hold unlabelled clips (label −1, --TRANSFER_FR, B021): CE against the
    label where there is one; on unlabelled clips, cross-entropy against the routed teachers' T = 1 mixture
    Σ_k w_k·softmax(t_k) ("soft") or its top-1 class ("hard", the self-training control). Pass it to kd_objective
    as ce_i, so an unlabelled clip gets (1 − λ)·teacher-CE + λ·KD.
    """
    p_t = (weights.unsqueeze(-1) * t_logits.float().softmax(-1)).sum(1)            # (B,C)
    if target == "hard":
        p_t = F.one_hot(p_t.argmax(-1), p_t.shape[-1]).float()
    ce_unl = -(p_t * F.log_softmax(s_logits.float(), dim=-1)).sum(-1)
    ce_lab = F.cross_entropy(s_logits.float(), labels.clamp_min(0), reduction="none")
    return torch.where(labels >= 0, ce_lab, ce_unl)
