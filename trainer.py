## trainer.py
"""
Supervised Fine-Tuning (SFT) Trainer for DeepSeekMath.

Implements the supervised fine-tuning stage described in the paper,
training the PolicyModel on the curated instruction-tuning dataset
(≈ 776K examples) with chain-of-thought, program-of-thought, and
tool-integrated reasoning formats.

Key characteristics:
- 500 training steps with batch size 256 and constant learning rate 5e-5.
- Cross-entropy loss over target tokens (ignoring padding).
- Mixed-precision (FP16) training support.
- Checkpoint saving and logging (W&B / TensorBoard).
- Reproducibility via fixed random seeds.
"""

# ---------------------------------------------------------------------------
# Imports
# ---------------------------------------------------------------------------
import os
import time
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

from config import Config
from model import PolicyModel
from utils import set_seed, create_optimizer, get_lr_scheduler, write_json


# ---------------------------------------------------------------------------
# SupervisedTrainer Class
# ---------------------------------------------------------------------------
class SupervisedTrainer:
    """
    Trainer for the Supervised Fine-Tuning (SFT) stage.

    Attributes:
        model (PolicyModel): The policy model to be fine-tuned.
        dataloader (DataLoader): Provides batches of tokenized instruction data.
        optimizer (Optimizer): Optimizer for updating model parameters.
        scheduler (Optional[LambdaLR]): Learning-rate scheduler (constant by default).
        config (Config): Central configuration object.
        device (torch.device): Device on which the model and data reside.
        scaler (GradScaler): Mixed-precision gradient scaler (enabled for FP16).
        current_step (int): Counter tracking the current training step.
        best_metric (float): Best evaluation metric observed during training.
    """

    def __init__(
        self,
        model: PolicyModel,
        dataloader: DataLoader,
        optimizer: Optimizer,
        scheduler: Optional[LambdaLR],
        config: Config,
    ) -> None:
        """
        Initialize the SupervisedTrainer.

        Args:
            model: Pre-initialized PolicyModel instance.
            dataloader: DataLoader yielding batches of tokenized instruction data.
            optimizer: Optimizer for model parameters.
            scheduler: Optional learning-rate scheduler.
            config: Central configuration object.

        Raises:
            ValueError: If model, dataloader, or optimizer is None.
        """
        if model is None:
            raise ValueError("model must not be None")
        if dataloader is None:
            raise ValueError("dataloader must not be None")
        if optimizer is None:
            raise ValueError("optimizer must not be None")

        self.model: PolicyModel = model
        self.dataloader: DataLoader = dataloader
        self.optimizer: Optimizer = optimizer
        self.scheduler: Optional[LambdaLR] = scheduler
        self.config: Config = config

        # Determine device
        self.device: torch.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.model.to(self.device)

        # Mixed-precision setup
        self.precision: str = config.get("sft.precision", "fp16")
        self.use_amp: bool = self.precision in ("fp16", "bf16")
        self.scaler: GradScaler = GradScaler(enabled=self.use_amp)

        # Training state
        self.current_step: int = 0
        self.best_metric: float = 0.0

        # Logging interval & checkpoint interval from config
        self.log_interval: int = config.get("logging.log_interval_steps", 100)
        self.save_interval: int = config.get("logging.save_interval_steps", 1000)
        self.checkpoint_dir: str = config.get(
            "logging.checkpoint_dir", "./checkpoints"
        )

        # Ensure checkpoint directory exists
        os.makedirs(self.checkpoint_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Training entry point
    # ------------------------------------------------------------------
    def train(self) -> None:
        """
        Run the supervised fine-tuning loop for the configured number of steps.

        The loop iterates over the dataloader, performing one optimization step
        per batch. Training stops after ``cfg.sft.num_steps`` steps or when the
        dataloader is exhausted (whichever comes first).

        Side Effects:
            - Updates model parameters.
            - Logs loss and learning rate at configured intervals.
            - Saves checkpoints at configured intervals.
        """
        # Set random seed for reproducibility
        seed: int = self.config.get("logging.seed", 42)
        set_seed(seed)

        # Set model to training mode
        self.model.train()

        # Total number of training steps from config
        total_steps: int = self.config.get("sft.num_steps", 500)

        # Create an iterator over the dataloader that can be reused
        data_iter = iter(self.dataloader)

        while self.current_step < total_steps:
            try:
                batch = next(data_iter)
            except StopIteration:
                # Re-create iterator if dataset is smaller than total steps
                data_iter = iter(self.dataloader)
                batch = next(data_iter)

            # Move batch to device
            batch = self._move_batch_to_device(batch)

            # Perform one training step
            loss: float = self.train_step(batch)

            # Step the scheduler if provided
            if self.scheduler is not None:
                self.scheduler.step()

            # Logging
            if self.current_step > 0 and self.current_step % self.log_interval == 0:
                lr: float = self.optimizer.param_groups[0]["lr"]
                self._log_metrics(step=self.current_step, loss=loss, lr=lr)

            # Checkpointing
            if (
                self.current_step > 0
                and self.current_step % self.save_interval == 0
            ):
                self.save_checkpoint(
                    os.path.join(
                        self.checkpoint_dir,
                        f"step_{self.current_step}.safetensors",
                    )
                )

            self.current_step += 1

        # Save final checkpoint
        self.save_checkpoint(
            os.path.join(self.checkpoint_dir, "final.safetensors")
        )

    # ------------------------------------------------------------------
    # Single training step
    # ------------------------------------------------------------------
    def train_step(self, batch: Dict[str, torch.Tensor]) -> float:
        """
        Perform one optimization step on a single batch.

        Args:
            batch: Dictionary containing:
                - input_ids: Tensor of shape [batch_size, seq_len]
                - attention_mask: Tensor of shape [batch_size, seq_len]
                - target_ids: Tensor of shape [batch_size, seq_len] (shifted labels)

        Returns:
            The scalar loss value for this batch.

        Raises:
            RuntimeError: If loss becomes NaN or Inf.
        """
        self.optimizer.zero_grad()

        input_ids: torch.Tensor = batch["input_ids"]
        attention_mask: torch.Tensor = batch["attention_mask"]
        target_ids: torch.Tensor = batch["target_ids"]

        # Mixed-precision forward pass
        with autocast(enabled=self.use_amp, dtype=torch.float16):
            logits: torch.Tensor = self.model.forward(
                input_ids=input_ids, attention_mask=attention_mask
            )

            # Compute cross-entropy loss, ignoring padding tokens
            # Logits: [batch, seq_len, vocab] -> [batch * (seq_len-1), vocab]
            # Targets: [batch, seq_len-1] (shifted by one, last token is pad)
            loss_fct: nn.CrossEntropyLoss = nn.CrossEntropyLoss(
                ignore_index=self.config.get("tokenizer.pad_token_id", 0)
            )
            loss: torch.Tensor = loss_fct(
                logits[:, :-1, :].reshape(-1, self.config.model.vocab_size),
                target_ids[:, 1:].reshape(-1),
            )

        # Check for NaN/Inf loss
        if torch.isnan(loss) or torch.isinf(loss):
            raise RuntimeError(f"Loss became {'NaN' if torch.isnan(loss) else 'Inf'} at step {self.current_step}")

        # Backward pass with gradient scaling (for mixed precision)
        self.scaler.scale(loss).backward()

        # Gradient clipping
        clip_val: float = self.config.get("train.gradient_clipping", 1.0)
        self.scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), clip_val)

        # Optimizer step
        self.scaler.step(self.optimizer)
        self.scaler.update()

        return loss.item()

    # ------------------------------------------------------------------
    # Checkpoint saving
    # ------------------------------------------------------------------
    def save_checkpoint(self, path: str) -> None:
        """
        Save the current training state to disk.

        Saves:
            - Model state dict (using safetensors format if available)
            - Optimizer state dict
            - Scheduler state dict (if applicable)
            - Current training step
            - Configuration snapshot

        Args:
            path: File path (without extension) where the checkpoint will be saved.

        Side Effects:
            - Writes files to disk.
        """
        # Ensure the directory exists
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

        # Prepare checkpoint dictionary
        checkpoint: Dict[str, Any] = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "current_step": self.current_step,
            "config": self.config.to_dict(),
        }

        if self.scheduler is not None:
            checkpoint["scheduler_state_dict"] = self.scheduler.state_dict()

        # Save model weights using safetensors if available, otherwise torch.save
        safetensors_path = path + ".safetensors"
        try:
            from safetensors.torch import save_file as safe_save

            safe_save(self.model.state_dict(), safetensors_path)
        except ImportError:
            # Fallback to native PyTorch save
            torch.save(self.model.state_dict(), path + ".pt")

        # Save the rest of the checkpoint as a .pt file
        torch.save(checkpoint, path + ".pt")

        # Also save a JSON config snapshot for reproducibility
        config_snapshot_path = path + "_config.json"
        write_json(self.config.to_dict(), config_snapshot_path)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _move_batch_to_device(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Move all tensors in a batch to the configured device.

        Args:
            batch: Dictionary of tensors.

        Returns:
            Dictionary with tensors moved to device.
        """
        return {k: v.to(self.device) for k, v in batch.items()}

    def _log_metrics(
        self, step: int, loss: float, lr: float, **kwargs: Any
    ) -> None:
        """
        Log training metrics to console and optionally to W&B.

        Args:
            step: Current training step.
            loss: Current batch loss.
            lr: Current learning rate.
            **kwargs: Additional metrics to log.
        """
        log_msg: str = (
            f"Step {step:>6d} | Loss: {loss:.4f} | LR: {lr:.2e}"
        )
        for k, v in kwargs.items():
            log_msg += f" | {k}: {v}"
        print(log_msg)

        # If W&B is configured, log there as well
        if self.config.get("logging.framework") == "wandb":
            try:
                import wandb

                wandb.log({"loss": loss, "lr": lr, "step": step})
            except ImportError:
                pass


# ---------------------------------------------------------------------------
# Factory function (convenience)
# ---------------------------------------------------------------------------
def build_supervised_trainer(
    model: PolicyModel,
    dataloader: DataLoader,
    config: Optional[Config] = None,
) -> SupervisedTrainer:
    """
    Convenience factory that creates a SupervisedTrainer with optimizer and
    scheduler derived from the configuration.

    Args:
        model: PolicyModel instance.
        dataloader: DataLoader for instruction-tuning data.
        config: Configuration object (defaults to global cfg if None).

    Returns:
        Configured SupervisedTrainer ready for training.
    """
    if config is None:
        from config import cfg

        config = cfg

    # Extract SFT hyperparameters from config
    lr: float = config.get("sft.learning_rate", 5e-5)
    weight_decay: float = config.get("sft.optimizer.weight_decay", 0.1)
    beta1: float = config.get("sft.optimizer.beta1", 0.9)
    beta2: float = config.get("sft.optimizer.beta2", 0.95)
    num_steps: int = config.get("sft.num_steps", 500)
    warmup_steps: int = config.get("sft.warmup_steps", 0)

    # Create optimizer
    optimizer: Optimizer = create_optimizer(
        model=model,
        lr=lr,
        weight_decay=weight_decay,
    )

    # Create scheduler (constant LR by default)
    scheduler: Optional[LambdaLR] = get_lr_scheduler(
        optimizer=optimizer,
        warmup_steps=warmup_steps,
        total_steps=num_steps,
    )

    return SupervisedTrainer(
        model=model,
        dataloader=dataloader,
        optimizer=optimizer,
        scheduler=scheduler,
        config=config,
    )
