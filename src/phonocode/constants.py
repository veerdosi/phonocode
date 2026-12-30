"""Pinned constants for monolingual Chatterbox and PhonoCode WSP constraints."""

from __future__ import annotations

from typing import Final

PINNED_REPO_ID: Final[str] = "ResembleAI/chatterbox"

ALLOWED_BASE_FILES: Final[frozenset[str]] = frozenset(
    {
        "ve.safetensors",
        "t3_cfg.safetensors",
        "s3gen.safetensors",
        "tokenizer.json",
        "conds.pt",
    }
)

EDITABLE_WEIGHT_FILES: Final[frozenset[str]] = frozenset(
    {
        "t3_cfg.safetensors",
        "s3gen.safetensors",
    }
)

IMMUTABLE_BASE_FILES: Final[frozenset[str]] = frozenset(
    {
        "tokenizer.json",
        "ve.safetensors",
        "conds.pt",
    }
)

FORBIDDEN_MULTILINGUAL_PATTERNS: Final[tuple[str, ...]] = (
    "mtl_",
    "t3_23lang",
    "t3_mtl23ls",
    "s3gen_v3",
    "grapheme_mtl",
    "multilingual",
)

FORBIDDEN_AST_SYMBOLS: Final[tuple[str, ...]] = (
    "torch.autograd",
    "backward",
    "torch.optim",
    "peft",
    "LoRA",
    "espeak",
    "phonemizer",
    "IndicXlit",
)

LOCKED_DECODING_KWARGS: Final[dict[str, float]] = {
    "exaggeration": 0.5,
    "cfg_weight": 0.5,
    "temperature": 0.8,
    "top_p": 1.0,
    "min_p": 0.05,
    "repetition_penalty": 1.2,
}

DEFAULT_SEED: Final[int] = 1337
SAMPLE_RATE: Final[int] = 24000

WEIGHT_FILE_EXTENSIONS: Final[frozenset[str]] = frozenset(
    {
        ".safetensors",
        ".pt",
        ".pth",
        ".bin",
        ".ckpt",
    }
)

DEFAULT_RUNNER_PATH: Final[str] = "src/phonocode/runner.py"
DEFAULT_EVAL_PATH: Final[str] = "eval/eval_dev.py"
