"""validate_flags rejects impossible flag combinations before any audio is decoded (no data, no model)."""

import pytest

from mtkd4ser.config import parse_args, validate_flags

MTKD = ["--PARADIGM", "MTKD", "--LINGUALITY", "Multilingual"]
ONE = {"en": ["en.pth"], "fr": ["fr.pth"]}
OOF = {"en": ["en1.pth", "en2.pth"], "fr": ["fr.pth"]}


@pytest.mark.parametrize("argv, t_ckpts, match", [
    (["--PARADIGM", "KD", "--OOF_K", "3", "--OOF_FOLD", "1"], {"teacher": ["t.pth"]}, "OOF_K is for FT teacher runs"),
    (MTKD + ["--OOF_K", "2", "--OOF_FOLD", "1"], ONE, "OOF_K is for FT teacher runs"),
    (MTKD + ["--TEACHER_DEV_DIAG", "1"], OOF, "TEACHER_DEV_DIAG"),
    (["--PARADIGM", "FT", "--TRANSFER_FR", "6"], {}, "TRANSFER_FR needs an FR teacher"),
    (["--PARADIGM", "KD", "--TRANSFER_FR", "6"], {"teacher": ["t.pth"]}, "TRANSFER_FR needs an FR teacher"),
    (MTKD + ["--TRANSFER_FR", "6", "--MIXUP", "1"], ONE, "TRANSFER_FR"),
    (MTKD + ["--TRANSFER_FR", "6", "--KD_GATE", "label"], ONE, "TRANSFER_FR"),
    (MTKD + ["--MIXUP", "1", "--KD_GATE", "label"], ONE, "MIXUP 1 does not support"),
    (MTKD + ["--MIXUP", "1"], OOF, "MIXUP 1 does not support"),
    (["--PARADIGM", "KD", "--MIXUP", "1"], {"teacher": ["a.pth", "b.pth"]}, "MIXUP 1 does not support"),
    (MTKD + ["--TRANSFER_FR", "6", "--OOF_K", "2", "--OOF_FOLD", "1"], ONE, "OOF_K|TRANSFER_FR"),
    (MTKD + ["--TRANSFER_FR", "6", "--BALANCE_LANG", "1"], ONE, "BALANCE_LANG"),
])
def test_rejected(argv, t_ckpts, match):
    with pytest.raises(ValueError, match=match):
        validate_flags(parse_args(argv), t_ckpts)


@pytest.mark.parametrize("argv, t_ckpts", [
    (["--PARADIGM", "FT", "--OOF_K", "3", "--OOF_FOLD", "2"], {}),          # OOF teacher run
    (["--PARADIGM", "FT", "--MIXUP", "1"], {}),                              # mixup without teachers
    (MTKD + ["--MIXUP", "1"], ONE),                                          # live teachers (B017)
    (MTKD + ["--KD_GATE", "label"], OOF),                                    # OOF lists + gate
    (MTKD + ["--TRANSFER_FR", "6"], ONE),
    (MTKD + ["--TEACHER_DEV_DIAG", "1"], ONE),
    (["--PARADIGM", "FT", "--TRAINING", "0", "--TRANSFER_FR", "6"], {}),    # eval-only never checks
    (MTKD + ["--TRAINING", "0", "--MIXUP", "1", "--KD_GATE", "label"], {}),
])
def test_accepted(argv, t_ckpts):
    validate_flags(parse_args(argv), t_ckpts)
