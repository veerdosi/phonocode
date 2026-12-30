"""PhonoCode baselines package.

Exports only zero-gradient causal controls by default.
The strictly isolated gradient ceiling (`baselines.lora_ceiling`) is intentionally
NOT imported here and must never be imported by PhonoCode WSP scripts.
"""

from baselines.random_edit_control import (
    IMMUTABLE_FILES,
    EDITABLE_CHECKPOINT_FILES,
    generate_random_edit_control,
)

__all__ = [
    "IMMUTABLE_FILES",
    "EDITABLE_CHECKPOINT_FILES",
    "generate_random_edit_control",
]
