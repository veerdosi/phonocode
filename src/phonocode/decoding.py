"""Locked deterministic seeding and decoding validation for Chatterbox."""

from __future__ import annotations

import math
import random
from typing import Any

import numpy as np
import torch

from phonocode.constants import DEFAULT_SEED, LOCKED_DECODING_KWARGS
from phonocode.interfaces import DecodingConfig


def seed_everything(seed: int = DEFAULT_SEED) -> int:
    """Seed Python, NumPy, and PyTorch RNGs and enable deterministic flags."""
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError(f"seed must be a non-negative int, got {seed!r}")

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    if hasattr(torch, "use_deterministic_algorithms"):
        torch.use_deterministic_algorithms(True, warn_only=True)

    return seed


def validate_locked_decoding(cfg: DecodingConfig) -> DecodingConfig:
    """Assert that DecodingConfig strictly matches locked WSP decoding values."""
    if not isinstance(cfg, DecodingConfig):
        raise TypeError(f"Expected DecodingConfig, got {type(cfg).__name__}")

    if not isinstance(cfg.seed, int) or isinstance(cfg.seed, bool) or cfg.seed < 0:
        raise ValueError(f"Invalid seed in DecodingConfig: {cfg.seed!r}")

    mismatches: list[str] = []
    for key, expected in LOCKED_DECODING_KWARGS.items():
        actual = getattr(cfg, key)
        if not isinstance(actual, (int, float)) or isinstance(actual, bool) or math.isnan(actual):
            mismatches.append(f"{key}={actual!r} (expected {expected!r})")
        elif float(actual) != float(expected):
            mismatches.append(f"{key}={actual!r} (expected {expected!r})")

    if mismatches:
        raise ValueError(
            "DecodingConfig violates locked WSP decoding hyperparameters: "
            + ", ".join(mismatches)
        )

    return cfg


def get_locked_generation_kwargs(cfg: DecodingConfig | None = None) -> dict[str, Any]:
    """Validate and return a fresh dict of locked Chatterbox generation kwargs."""
    effective_cfg = DecodingConfig() if cfg is None else cfg
    validate_locked_decoding(effective_cfg)
    return {
        "exaggeration": float(effective_cfg.exaggeration),
        "cfg_weight": float(effective_cfg.cfg_weight),
        "temperature": float(effective_cfg.temperature),
        "top_p": float(effective_cfg.top_p),
        "min_p": float(effective_cfg.min_p),
        "repetition_penalty": float(effective_cfg.repetition_penalty),
    }
