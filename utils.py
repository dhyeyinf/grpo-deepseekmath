## utils.py

import torch
import random
import numpy as np
import json
from typing import Any, Dict, Optional, Union

def set_seed(seed: int = 42) -> None:
    """
    Set random seeds for reproducibility across Python, NumPy, PyTorch, and CUDA.

    Args:
        seed (int): Random seed value. Defaults to 42.

    Config Alignment:
        Uses seed from configuration sections (e.g., base_pretraining.seed, sft.seed).
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # Ensure deterministic behavior in CuDNN
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def get_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    total_steps: int
) -> torch.optim.lr_scheduler.LambdaLR:
    """
    Create a learning rate scheduler with either constant or multi-step decay.

    Args:
        optimizer (torch.optim.Optimizer): Optimizer instance.
        warmup_steps (int): Steps for linear LR warmup. Defaults to 0 (constant LR).
        total_steps (int): Total training steps.

    Returns:
        torch.optim.lr_scheduler.LambdaLR: Learning rate scheduler.

    Logic:
        - If warmup_steps == 0: Constant learning rate (1.0 multiplier).
        - Else: Multi-step decay (warmup → 80% decay → 90% decay).
    """
    if warmup_steps < 0 or total_steps <= 0:
        raise ValueError("warmup_steps must be >= 0 and total_steps > 0")
    
    if warmup_steps == 0:
        # Constant learning rate
        return torch.optim.lr_scheduler.LambdaLR(
            optimizer, lr_lambda=lambda _: 1.0
        )
    
    # Clamp warmup_steps to total_steps to avoid invalid schedules
    warmup_steps = min(warmup_steps, total_steps)
    eight_percent = 0.8 * total_steps
    nine_percent = 0.9 * total_steps

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return step / warmup_steps
        elif step < eight_percent:
            return 1.0
        elif step < nine_percent:
            return 0.316  # 31.6% of peak LR
        else:
            return 0.10  # 10% of peak LR

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

def create_optimizer(
    model: torch.nn.Module,
    lr: float,
    weight_decay: float
) -> torch.optim.Optimizer:
    """
    Create AdamW optimizer with fixed betas (0.9, 0.95) as per config.yaml.

    Args:
        model (torch.nn.Module): Model to optimize.
        lr (float): Learning rate.
        weight_decay (float): Weight decay factor.

    Returns:
        torch.optim.Optimizer: AdamW optimizer instance.

    Config Alignment:
        Matches optimizer configurations in config.yaml (beta1=0.9, beta2=0.95).
    """
    return torch.optim.AdamW(
        params=model.parameters(),
        lr=lr,
        betas=(0.9, 0.95),
        weight_decay=weight_decay
    )

def print_params(model: torch.nn.Module) -> None:
    """
    Print total and trainable parameter counts for model transparency.

    Args:
        model (torch.nn.Module): Model instance.

    Config Alignment:
        Independent of config; used for diagnostic purposes.
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

def write_json(data: Dict[str, Any], filepath: str) -> None:
    """
    Serialize a dictionary to a JSON file with indentation for readability.

    Args:
        data (Dict[str, Any]): Data to serialize.
        filepath (str): Path to save the JSON file.

    Config Alignment:
        Used to save configuration snapshots, metrics, or results.
    """
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, sort_keys=True)
