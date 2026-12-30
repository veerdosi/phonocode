"""Read-only PyTorch forward-hook mechanistic microscopes for Chatterbox T3 and S3Gen."""

from probes.inspect_s3gen import inspect_s3gen
from probes.inspect_t3 import (
    analyze_tokenizer_bpe,
    compute_module_checksum,
    inspect_t3,
)

__all__ = [
    "analyze_tokenizer_bpe",
    "compute_module_checksum",
    "inspect_s3gen",
    "inspect_t3",
]
