"""Routing + distillation-loss tests.  Run:  pytest -q tests"""

import torch
import torch.nn.functional as F

from mtkd4ser.distill import (
    ConfidenceRouter, CosineRouter, LanguageRouter, UniformRouter, distill_loss, kl_per_sample,
)

EN, FR = 0, 2


def _rand(B=6, K=2, C=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(B, C, generator=g), torch.randn(B, K, C, generator=g)


def test_kl_matches_torch_reference():
    s, t = _rand()
    T = 3.0
    ours = kl_per_sample(s, t, T)                                    # (B,K)
    for k in range(t.shape[1]):
        ref = F.kl_div(F.log_softmax(s / T, -1), F.softmax(t[:, k] / T, -1), reduction="none").sum(-1) * T * T
        assert torch.allclose(ours[:, k], ref, atol=1e-5)


def test_language_routing_is_per_sample():
    """An FR sample must get exactly zero weight on the EN teacher, whatever the batch mix."""
    s, t = _rand(B=4)
    lang = torch.tensor([EN, EN, EN, FR])
    w = LanguageRouter(["en", "fr"])(s, t, lang)
    assert torch.equal(w, torch.tensor([[1., 0.], [1., 0.], [1., 0.], [0., 1.]]))

    # Loss on the mixed batch == mean of each sample distilled from its own teacher only
    T = 5.0
    loss = distill_loss(s, t, w, T)
    own = torch.stack([kl_per_sample(s[i:i + 1], t[i:i + 1, [0 if l == EN else 1]], T)[0, 0]
                       for i, l in enumerate(lang.tolist())]).mean()
    assert torch.allclose(loss, own, atol=1e-5)


def test_language_routing_differs_from_uniform_on_mixed_batch():
    """Regression for the old bug: batch-averaged weights made language == uniform on a 50/50 batch."""
    s, t = _rand(B=4, seed=1)
    lang = torch.tensor([EN, FR, EN, FR])
    w_lang = LanguageRouter(["en", "fr"])(s, t, lang)
    w_uni = UniformRouter(["en", "fr"])(s, t, lang)
    assert not torch.allclose(distill_loss(s, t, w_lang, 5.0), distill_loss(s, t, w_uni, 5.0))


def test_language_routing_unknown_language_falls_back_to_uniform():
    s, t = _rand(B=2)
    w = LanguageRouter(["en", "fr"])(s, t, torch.tensor([1, EN]))   # 1 = no teacher for it
    assert torch.allclose(w[0], torch.tensor([0.5, 0.5]))
    assert torch.allclose(w[1], torch.tensor([1.0, 0.0]))


def test_cosine_routing_varies_per_sample():
    s = torch.tensor([[5., 0, 0, 0], [0, 5., 0, 0]])
    t = torch.tensor([[[5., 0, 0, 0], [0, 5., 0, 0]],
                      [[5., 0, 0, 0], [0, 5., 0, 0]]])
    w = CosineRouter(["en", "fr"], tau=0.25)(s, t, torch.tensor([EN, EN]))
    assert w[0, 0] > 0.9 and w[1, 1] > 0.9
    assert torch.allclose(w.sum(1), torch.ones(2))


def test_confidence_routing_is_not_flat():
    """A confident teacher vs an uncertain one must get clearly different weights."""
    s = torch.zeros(1, 4)
    t = torch.tensor([[[8., 0, 0, 0], [0.2, 0.1, 0, 0]]])
    w = ConfidenceRouter(["en", "fr"], tau=0.1)(s, t, torch.tensor([EN]))
    assert w[0, 0] > 0.95


def test_weights_detached_and_normalised():
    s, t = _rand()
    s.requires_grad_(True)
    lang = torch.tensor([EN, FR] * 3)
    for r in (UniformRouter(["en", "fr"]), LanguageRouter(["en", "fr"]),
              CosineRouter(["en", "fr"]), ConfidenceRouter(["en", "fr"])):
        w = r(s, t, lang)
        assert not w.requires_grad
        assert torch.allclose(w.sum(1), torch.ones(len(s)), atol=1e-6)


def test_single_teacher_kd_is_k1():
    s, t = _rand(K=1)
    w = UniformRouter(["teacher"])(s, t, torch.zeros(len(s), dtype=torch.long))
    assert torch.allclose(distill_loss(s, t, w, 2.0), kl_per_sample(s, t, 2.0).mean())


def test_kd_objective_default_is_the_standard_loss():
    from mtkd4ser.distill import distill_loss, kd_objective
    torch.manual_seed(0)
    s, t = torch.randn(6, 4), torch.randn(6, 2, 4)
    y, w = torch.randint(0, 4, (6,)), torch.softmax(torch.randn(6, 2), -1)
    loss, ce, kd = kd_objective(s, y, t, w, 0.25, 5.0)
    ref = 0.75 * F.cross_entropy(s, y) + 0.25 * distill_loss(s, t, w, 5.0)
    assert torch.equal(loss, ref)
    # keeping every teacher with a mask gives the same loss (weights sum to 1 per sample)
    assert torch.allclose(kd_objective(s, y, t, w, 0.25, 5.0, keep=torch.ones(2))[0], ref, atol=1e-6)


def test_kd_teachers_dropped_teacher_clips_get_plain_ce():
    """--KD_TEACHERS en with language routing: FR clips (routed to the FR teacher) are trained as in FT."""
    from mtkd4ser.distill import distill_loss, kd_objective
    torch.manual_seed(1)
    s, t, y = torch.randn(4, 4), torch.randn(4, 2, 4), torch.randint(0, 4, (4,))
    w = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])           # 2 EN clips, 2 FR clips
    loss, _, kd = kd_objective(s, y, t, w, 0.25, 5.0, keep=torch.tensor([1.0, 0.0]))
    ce_i = F.cross_entropy(s, y, reduction="none")
    kl_en = distill_loss(s[:2], t[:2], w[:2], 5.0) * 2 / 4                       # batch mean over all 4 clips
    expected = ((0.75 * ce_i[:2]).sum() + ce_i[2:].sum()) / 4 + 0.25 * kl_en
    assert torch.allclose(loss, expected, atol=1e-6) and torch.allclose(kd, kl_en, atol=1e-6)
    # the FR clips' gradient is exactly the CE gradient: no KD term reaches them
    s_ = s.clone().requires_grad_(True)
    kd_objective(s_, y, t, w, 0.25, 5.0, keep=torch.tensor([1.0, 0.0]))[0].backward()
    s2 = s.clone().requires_grad_(True)
    (F.cross_entropy(s2, y, reduction="none")[2:].sum() / 4).backward()
    assert torch.allclose(s_.grad[2:], s2.grad[2:], atol=1e-6)


def test_kd_gate_per_clip_mask_drops_wrong_teacher_only():
    """--KD_GATE label: a (B,K) mask; a clip whose routed teacher's top-1 is wrong gets plain CE, others unchanged."""
    from mtkd4ser.distill import distill_loss, kd_objective
    torch.manual_seed(2)
    s, y = torch.randn(4, 4), torch.tensor([0, 1, 2, 3])
    t = torch.full((4, 2, 4), -3.0)
    for i, c in enumerate([0, 1, 2, 0]):          # clip 3: both teachers say class 0, label is 3
        t[i, :, c] = 3.0
    w = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    gate = (t.argmax(-1) == y.unsqueeze(1)).float()
    assert gate[:3].sum(1).tolist() == [2.0, 2.0, 2.0] and gate[3].sum() == 0
    loss, _, kd = kd_objective(s, y, t, w, 0.25, 5.0, keep=gate)
    ce_i = F.cross_entropy(s, y, reduction="none")
    kl = distill_loss(s[:3], t[:3], w[:3], 5.0) * 3 / 4
    expected = ((0.75 * ce_i[:3]).sum() + ce_i[3]) / 4 + 0.25 * kl
    assert torch.allclose(loss, expected, atol=1e-6) and torch.allclose(kd, kl, atol=1e-6)


def test_kd_objective_ce_override():
    """ce_i (e.g. mixup's mixed-label CE) replaces CE(s, labels); with ce_i = CE it is unchanged."""
    from mtkd4ser.distill import distill_loss, kd_objective
    torch.manual_seed(3)
    s, t, y = torch.randn(5, 4), torch.randn(5, 2, 4), torch.randint(0, 4, (5,))
    w = torch.softmax(torch.randn(5, 2), -1)
    ce_i = F.cross_entropy(s, y, reduction="none")
    assert torch.allclose(kd_objective(s, y, t, w, 0.25, 5.0, ce_i=ce_i)[0], kd_objective(s, y, t, w, 0.25, 5.0)[0])
    other = ce_i * 0 + 2.0
    loss = kd_objective(s, y, t, w, 0.25, 5.0, ce_i=other)[0]
    assert torch.allclose(loss, 0.75 * 2.0 + 0.25 * distill_loss(s, t, w, 5.0))


def test_label_or_teacher_ce_uses_teacher_only_on_unlabelled_clips():
    import torch.nn.functional as F
    from mtkd4ser.distill import label_or_teacher_ce
    torch.manual_seed(0)
    s, t = torch.randn(4, 4), torch.randn(4, 2, 4)
    w = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5], [0.0, 1.0]])
    y = torch.tensor([2, -1, 1, -1])
    soft = label_or_teacher_ce(s, y, t, w, "soft")
    hard = label_or_teacher_ce(s, y, t, w, "hard")
    ce = F.cross_entropy(s, y.clamp_min(0), reduction="none")
    for i in (0, 2):                                   # labelled: plain CE, whatever the target mode
        assert torch.isclose(soft[i], ce[i]) and torch.isclose(hard[i], ce[i])
    for i in (1, 3):                                   # unlabelled: routed teacher (column 1) is the target
        p_t = t[i, 1].softmax(-1)
        assert torch.isclose(soft[i], -(p_t * s[i].log_softmax(-1)).sum())
        assert torch.isclose(hard[i], F.cross_entropy(s[i:i + 1], p_t.argmax().view(1)))
