"""Seeding, device choice, autocast and sync helpers.  Run:  pytest -q tests"""

import random

import numpy as np
import torch

from mtkd4ser.runtime import autocast, pick_device, set_seed, sync


def test_set_seed_is_reproducible():
    def draw():
        return torch.rand(3).tolist(), np.random.rand(3).tolist(), random.random()

    set_seed(7)
    first = draw()
    set_seed(7)
    assert draw() == first


def test_autocast_and_sync_are_noops_on_cpu():
    cpu = torch.device("cpu")
    x = torch.ones(2, 2)
    with autocast(cpu, True):
        y = x @ x
    assert y.dtype == torch.float32
    sync(cpu)


def test_pick_device_returns_a_device():
    assert isinstance(pick_device(), torch.device)
