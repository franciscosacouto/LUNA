from typing import Optional
import torch.nn as nn
from peft import LoraConfig, get_peft_model


def apply_lora(vision_encoder: nn.Module, r: int = 16, alpha: float = 16.0,
               dropout: float = 0.1, target_modules: Optional[list] = None) -> nn.Module:
    """Wrap vision_encoder attention layers with LoRA adapters via PEFT.

    Base weights are frozen by PEFT; only the low-rank A/B matrices are trainable.
    B is zero-initialized so the LoRA contribution starts at zero (pretrained behavior preserved).

    Args:
        target_modules: leaf layer names to adapt. Defaults to DaViT attention layers.
    """
    if target_modules is None:
        target_modules = ["qkv", "proj"]

    lora_config = LoraConfig(
        r=r,
        lora_alpha=alpha,
        target_modules=target_modules,
        lora_dropout=dropout,
        bias="none",
    )

    model = get_peft_model(vision_encoder, lora_config)
    model.print_trainable_parameters()
    return model
