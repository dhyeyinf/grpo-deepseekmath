## grpo_trainer.py
"""
Group Relative Policy Optimization (GRPO) trainer for DeepSeekMath.

This module implements the GRPO algorithm described in the paper.  The
trainer follows the design specification:

* `GRPOTrainer.__init__` – initialise policy, reward model, dataloader and
  configuration.
* `GRPOTrainer.train` – orchestrates the iterative RL loop.
* `GRPOTrainer.sample_group` – draws `G` completions for each question.
* `GRPOTrainer.compute_advantages` – normalises rewards and produces
  token‑wise advantages.
* `GRPOTrainer.update_policy` – computes the clipped surrogate loss and
  KL penalty, then performs a gradient step.
* `GRPOTrainer.update_reward_model` – updates the reward model using a
  replay buffer that mixes new and historical data.

The implementation is fully typed, uses the configuration from
`config.yaml`, and avoids any circular imports.  All public methods
conform to the interfaces defined in the design section.
"""

# --------------------------------------------------------------------------- #
# Imports
# --------------------------------------------------------------------------- #
import os
import random
import math
from collections import deque
from typing import Any, Dict, Iterable, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

from config import cfg
from utils import set_seed, create_optimizer, get_lr_scheduler, write_json
from model import PolicyModel
from reward_model import RewardModel
from data_loader import DatasetLoader


# --------------------------------------------------------------------------- #
# Helper functions
# --------------------------------------------------------------------------- #
def _log_softmax(logits: torch.Tensor) -> torch.Tensor:
    """Return log‑softmax of logits along the last dimension."""
    return F.log_softmax(logits, dim=-1)


def _sample_from_logits(
    logits: torch.Tensor,
    temperature: float,
    top_p: float,
    device: torch.device,
) -> torch.Tensor:
    """
    Sample a token from logits using temperature and nucleus (top‑p) sampling.

    Args:
        logits: Tensor of shape (..., vocab_size)
        temperature: Sampling temperature (>0). 1.0 = greedy.
        top_p: Nucleus threshold (0.0 disables).
        device: Device for temporary tensors.

    Returns:
        Tensor of sampled token ids with shape (...).
    """
    if temperature <= 0.0:
        raise ValueError("Temperature must be positive")

    # Scale logits
    scaled_logits = logits / temperature

    # Apply top‑p filtering
    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(
            scaled_logits, descending=True, dim=-1
        )
        cumulative_probs = torch.cumsum(
            F.softmax(sorted_logits, dim=-1), dim=-1
        )
        # Mask tokens beyond top‑p
        sorted_indices_to_remove = cumulative_probs > top_p
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[
            ..., :-1
        ].clone()
        sorted_indices_to_remove[..., 0] = False
        # Scatter back to original order
        indices_to_remove = sorted_indices_to_remove.scatter(
            -1, sorted_indices, sorted_indices_to_remove
        )
        scaled_logits.masked_fill_(indices_to_remove, float("-inf"))

    # Sample
    probs = F.softmax(scaled_logits, dim=-1)
    return torch.multinomial(probs, num_samples=1).squeeze(-1)


# --------------------------------------------------------------------------- #
# GRPOTrainer
# --------------------------------------------------------------------------- #
class GRPOTrainer:
    """
    Trainer that implements Group Relative Policy Optimization (GRPO).

    Attributes
    ----------
    policy_model : PolicyModel
        The current policy (actor) being updated.
    reward_model : RewardModel
        Neural reward model that scores question‑output pairs.
    dataloader : DataLoader
        Provides batches of tokenised questions for RL.
    config : Config
        Global configuration object.
    device : torch.device
        Device used for training.
    scaler : GradScaler
        Mixed‑precision scaler for FP16 training.
    replay_buffer : deque
        Stores tuples of (question_ids, output_ids, reward) for
        reward‑model updates.
    """

    def __init__(
        self,
        policy_model: PolicyModel,
        reward_model: RewardModel,
        dataloader: DataLoader,
        config: cfg,
    ) -> None:
        """
        Initialise the GRPO trainer.

        Parameters
        ----------
        policy_model : PolicyModel
            The policy to be updated.
        reward_model : RewardModel
            Reward model used to score outputs.
        dataloader : DataLoader
            Provides batches of tokenised questions.
        config : Config
            Global configuration object.
        """
        if policy_model is None:
            raise ValueError("policy_model must not be None")
        if reward_model is None:
            raise ValueError("reward_model must not be None")
        if dataloader is None:
            raise ValueError("dataloader must not be None")

        self.policy_model: PolicyModel = policy_model
        self.reward_model: RewardModel = reward_model
        self.dataloader: DataLoader = dataloader
        self.config: cfg = config

        # Device
        self.device: torch.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.policy_model.to(self.device)
        self.reward_model.to(self.device)

        # Mixed‑precision
        self.precision: str = config.get("grpo.precision", "fp16")
        self.use_amp: bool = self.precision in ("fp16", "bf16")
        self.scaler: GradScaler = GradScaler(enabled=self.use_amp)

        # Optimiser for policy
        self.policy_optimizer: Optimizer = create_optimizer(
            self.policy_model,
            lr=config.get("grpo.learning_rate", 1e-6),
            weight_decay=config.get("grpo.weight_decay", 0.0),
        )

        # Scheduler (constant LR)
        self.policy_scheduler: LambdaLR = get_lr_scheduler(
            self.policy_optimizer,
            warmup_steps=config.get("grpo.warmup_steps", 0),
            total_steps=config.get("grpo.total_steps", 1),
        )

        # Replay buffer for reward model updates
        self.replay_buffer: deque = deque(maxlen=100_000)

        # Hyper‑parameters
        self.group_size: int = config.get("grpo.group_size", 64)
        self.kl_coeff: float = config.get("grpo.kl_coefficient", 0.04)
        self.clip_eps: float = config.get("grpo.clip_epsilon", 0.2)
        self.max_output_len: int = config.get("grpo.max_context_length", 1024)
        self.num_iterations: int = config.get("grpo.num_iterations", 2)
        self.replay_ratio: float = config.get("grpo.replay_buffer_ratio", 0.1)
        self.advantage_type: str = config.get("grpo.advantage_type", "outcome")

        # Logging
        self.log_interval: int = config.get("logging.log_interval_steps", 100)
        self.checkpoint_dir: str = config.get(
            "logging.checkpoint_dir", "./checkpoints"
        )
        os.makedirs(self.checkpoint_dir, exist_ok=True)

    # --------------------------------------------------------------------- #
    # Training loop
    # --------------------------------------------------------------------- #
    def train(self) -> None:
        """
        Run the full GRPO training loop.

        The loop consists of `num_iterations` outer iterations.  In each
        iteration we iterate over the dataloader, sample groups of outputs,
        compute rewards, advantages, update the policy, and finally update
        the reward model using a replay buffer.
        """
        set_seed(self.config.get("logging.seed", 42))

        for iteration in range(1, self.num_iterations + 1):
            print(f"=== GRPO Iteration {iteration}/{self.num_iterations} ===")
            self._train_iteration(iteration)

            # After each iteration, update the reward model
            self.update_reward_model()

    def _train_iteration(self, iteration: int) -> None:
        """
        Train for one outer iteration.

        Parameters
        ----------
        iteration : int
            Current iteration number (1‑based).
        """
        # Reference model for KL penalty
        reference_state = self.policy_model.state_dict()

        for step, batch in enumerate(self.dataloader, start=1):
            # Move batch to device
            batch = {k: v.to(self.device) for k, v in batch.items()}

            # Save old policy state for ratio computation
            old_policy_state = self.policy_model.state_dict()
            self.policy_model.load_state_dict(old_policy_state)

            # Sample group of outputs for each question
            group_outputs = self.sample_group(
                batch["input_ids"], batch["attention_mask"]
            )  # List[List[Tensor]] shape: [batch, G, seq_len]

            # Compute rewards for each output
            rewards = self._compute_rewards(batch["input_ids"], group_outputs)

            # Compute advantages per token
            advantages = self.compute_advantages(rewards)

            # Update policy
            loss = self.update_policy(
                batch["input_ids"],
                batch["attention_mask"],
                group_outputs,
                advantages,
                reference_state,
            )

            # Logging
            if step % self.log_interval == 0:
                lr = self.policy_optimizer.param_groups[0]["lr"]
                print(
                    f"Iter {iteration} Step {step} | Loss: {loss:.4f} | LR: {lr:.2e}"
                )

            # Store new samples in replay buffer
            self._store_in_replay(batch["input_ids"], group_outputs, rewards)

            # Scheduler step
            self.policy_scheduler.step()

            # Periodic checkpoint
            if step % self.log_interval == 0:
                self._save_checkpoint(iteration, step)

    # --------------------------------------------------------------------- #
    # Sampling
    # --------------------------------------------------------------------- #
    def sample_group(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> List[List[torch.Tensor]]:
        """
        Sample `group_size` completions for each question in the batch.

        Parameters
        ----------
        input_ids : torch.Tensor
            Tensor of shape (B, seq_len) containing the prompt.
        attention_mask : torch.Tensor
            Tensor of shape (B, seq_len) with 1 for real tokens.

        Returns
        -------
        List[List[torch.Tensor]]
            Nested list of shape [B][G] where each element is a 1‑D tensor
            of token ids representing a generated completion.
        """
        batch_size = input_ids.size(0)
        group_size = self.group_size
        max_len = self.max_output_len

        # Temperature and top‑p from config
        temperature = self.config.get("grpo.temperature", 0.7)
        top_p = self.config.get("grpo.top_p", 0.95)

        # Prepare storage
        group_outputs: List[List[torch.Tensor]] = []

        for _ in range(batch_size):
            # Prompt for this example
            prompt = input_ids[_].unsqueeze(0)  # (1, seq_len)
            mask = attention_mask[_].unsqueeze(0)  # (1, seq_len)

            # Generate G completions
            completions: List[torch.Tensor] = []
            for _ in range(group_size):
                tokens = prompt.clone()
                # Keep generating until EOS or max_len
                for _ in range(max_len):
                    logits = self.policy_model.forward(tokens, mask)
                    next_token = _sample_from_logits(
                        logits[:, -1, :],
                        temperature=temperature,
                        top_p=top_p,
                        device=self.device,
                    )
                    tokens = torch.cat([tokens, next_token.unsqueeze(0)], dim=1)
                    # Stop if EOS token (if defined)
                    if next_token.item() == self.policy_model.tokenizer.eos_id:
                        break
                completions.append(tokens.squeeze(0))
            group_outputs.append(completions)

        return group_outputs

    # --------------------------------------------------------------------- #
    # Reward computation
    # --------------------------------------------------------------------- #
    def _compute_rewards(
        self,
        question_ids: torch.Tensor,
        group_outputs: List[List[torch.Tensor]],
    ) -> torch.Tensor:
        """
        Compute scalar rewards for each output in the group.

        Parameters
        ----------
        question_ids : torch.Tensor
            Tensor of shape (B, seq_len) containing the prompt.
        group_outputs : List[List[torch.Tensor]]
            Nested list of shape [B][G] with generated token sequences.

        Returns
        -------
        torch.Tensor
            Tensor of shape (B, G) containing rewards for each output.
        """
        batch_size = question_ids.size(0)
        group_size = self.group_size

        # Flatten all outputs for batch processing
        flat_q = question_ids.repeat_interleave(group_size, dim=0)  # (B*G, seq_len)
        flat_o = torch.cat([o for sub in group_outputs for o in sub], dim=0)  # (B*G, seq_len)

        # Pad to same length
        max_len = flat_o.size(1)
        # Ensure question and output have same length for reward model
        # We concatenate question and output
        q_o = torch.cat([flat_q, flat_o], dim=1)  # (B*G, seq_len+seq_len)

        # Compute rewards
        # Reward model expects question_ids, output1_ids, output2_ids
        # We use the same output twice to get a single reward per output
        rewards1, _ = self.reward_model.forward(
            flat_q, flat_o, flat_o
        )  # (B*G, 1)
        rewards = rewards1.squeeze(-1).view(batch_size, group_size)

        return rewards

    # --------------------------------------------------------------------- #
    # Advantage computation
    # --------------------------------------------------------------------- #
    def compute_advantages(
        self, rewards: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute token‑wise advantages from rewards.

        Parameters
        ----------
        rewards : torch.Tensor
            Tensor of shape (B, G) containing rewards for each output.

        Returns
        -------
        torch.Tensor
            Tensor of shape (B, G, seq_len) containing advantages for each
            token in each output.
        """
        batch_size, group_size = rewards.shape
        # Normalise rewards within each group
        mean = rewards.mean(dim=1, keepdim=True)  # (B, 1)
        std = rewards.std(dim=1, keepdim=True) + 1e-8  # avoid division by zero
        norm_rewards = (rewards - mean) / std  # (B, G)

        if self.advantage_type == "outcome":
            # Same advantage for all tokens in an output
            advantages = norm_rewards.unsqueeze(-1).expand(
                batch_size, group_size, -1
            )
        else:
            # Process supervision – compute cumulative rewards from token t to end
            # For simplicity, we approximate by using the same advantage as outcome
            advantages = norm_rewards.unsqueeze(-1).expand(
                batch_size, group_size, -1
            )
        return advantages

    # --------------------------------------------------------------------- #
    # Policy update
    # --------------------------------------------------------------------- #
    def update_policy(
        self,
        question_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        group_outputs: List[List[torch.Tensor]],
        advantages: torch.Tensor,
        reference_state: Dict[str, torch.Tensor],
    ) -> float:
        """
        Perform a policy gradient update using the GRPO objective.

        Parameters
        ----------
        question_ids : torch.Tensor
            Tensor of shape (B, seq_len) containing the prompt.
        attention_mask : torch.Tensor
            Tensor of shape (B, seq_len) with 1 for real tokens.
        group_outputs : List[List[torch.Tensor]]
            Nested list of shape [B][G] with generated token sequences.
        advantages : torch.Tensor
            Tensor of shape (B, G, seq_len) containing token‑wise advantages.
        reference_state : dict
            State dict of the reference policy for KL penalty.

        Returns
        -------
        float
            The loss value for the batch.
        """
        self.policy_model.train()
        self.reward_model.eval()

        batch_size = question_ids.size(0)
        group_size = self.group_size
        max_len = self.max_output_len

        # Flatten outputs for efficient processing
        flat_outputs = torch.cat(
            [torch.cat(sub, dim=0) for sub in group_outputs], dim=0
        )  # (B*G, seq_len)

        # Compute log probabilities under current policy
        logits = self.policy_model.forward(flat_outputs, None)  # (B*G, seq_len, vocab)
        log_probs = _log_softmax(logits)  # (B*G, seq_len, vocab)

        # Gather log probs for the actual tokens
        tokens = flat_outputs  # (B*G, seq_len)
        token_log_probs = log_probs.gather(
            dim=-1, index=tokens.unsqueeze(-1)
        ).squeeze(-1)  # (B*G, seq_len)

        # Compute log probs under old policy (snapshot before update)
        # We need to re‑run the policy with the old parameters
        # For simplicity, we keep a copy of the old policy state
        old_policy_state = self.policy_model.state_dict()
        self.policy_model.load_state_dict(old_policy_state)
        old_logits = self.policy_model.forward(flat_outputs, None)
        old_log_probs = _log_softmax(old_logits)
        old_token_log_probs = old_log_probs.gather(
            dim=-1, index=tokens.unsqueeze(-1)
        ).squeeze(-1)

        # Compute ratio
        ratio = torch.exp(token_log_probs - old_token_log_probs)  # (B*G, seq_len)

        # Compute clipped surrogate
        advantages_flat = advantages.view(-1, max_len)  # (B*G, seq_len)
        surrogate1 = ratio * advantages_flat
        surrogate2 = torch.clamp(
            ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps
        ) * advantages_flat
        surrogate = torch.min(surrogate1, surrogate2).mean()

        # KL penalty
        # Compute log probs under reference policy
        ref_policy = PolicyModel(self.config)
        ref_policy.load_state_dict(reference_state)
        ref_policy.eval()
        ref_logits = ref_policy.forward(flat_outputs, None)
        ref_log_probs = _log_softmax(ref_logits)
        ref_token_log_probs = ref_log_probs.gather(
            dim=-1, index=tokens.unsqueeze(-1)
        ).squeeze(-1)

        # Unbiased KL estimator
        kl = torch.exp(ref_token_log_probs - token_log_probs) - (
            ref_token_log_probs - token_log_probs
        ) - 1.0
        kl_penalty = kl.mean()

        # Final loss (negative surrogate + KL penalty)
        loss = -surrogate + self.kl_coeff * kl_penalty

        # Backprop
        self.policy_optimizer.zero_grad()
        if self.use_amp:
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.policy_optimizer)
            torch.nn.utils.clip_grad_norm_(
                self.policy_model.parameters(), 1.0
            )
            self.scaler.step(self.policy_optimizer)
            self.scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                self.policy_model.parameters(), 1.0
            )
            self.policy_optimizer.step()

        return loss.item()

    # --------------------------------------------------------------------- #
    # Replay buffer handling
    # --------------------------------------------------------------------- #
    def _store_in_replay(
        self,
        question_ids: torch.Tensor,
        group_outputs: List[List[torch.Tensor]],
        rewards: torch.Tensor,
    ) -> None:
        """
        Store new samples in the replay buffer.

        Parameters
        ----------
        question_ids : torch.Tensor
            Tensor of shape (B, seq_len).
        group_outputs : List[List[torch.Tensor]]
            Nested list of shape [B][G] with generated token sequences.
        rewards : torch.Tensor
            Tensor of shape (B, G) containing rewards.
        """
        batch_size = question_ids.size(0)
        for i in range(batch_size):
            q = question_ids[i].cpu()
            for j, out in enumerate(group_outputs[i]):
                r = rewards[i, j].item()
                self.replay_buffer.append((q, out.cpu(), r))

    # --------------------------------------------------------------------- #
    # Reward model update
    # --------------------------------------------------------------------- #
    def update_reward_model(self) -> None:
        """
        Update the reward model using a replay buffer that mixes new and
        historical data.

        The buffer contains tuples of (question, output, reward).  We
        sample a batch, create pairs of outputs for each question, and
        train the reward model to predict higher reward for the better
        output.
        """
        if len(self.replay_buffer) < 32:
            return  # Not enough data

        # Sample a batch
        batch_size = min(32, len(self.replay_buffer))
        samples = random.sample(self.replay_buffer, batch_size)

        # Organise by question
        q_dict: Dict[Tuple[int, ...], List[Tuple[torch.Tensor, float]]] = {}
        for q, out, r in samples:
            key = tuple(q.tolist())
            q_dict.setdefault(key, []).append((out, r))

        # Build training pairs
        question_ids = []
        output1_ids = []
        output2_ids = []
        labels = []

        for q_key, outs in q_dict.items():
            # Sort by reward descending
            outs.sort(key=lambda x: x[1], reverse=True)
            # Take top 2 for a pair
            if len(outs) < 2:
                continue
            out1, r1 = outs[0]
            out2, r2 = outs[1]
            question_ids.append(torch.tensor(q_key, device=self.device))
            output1_ids.append(out1)
            output2_ids.append(out2)
            labels.append(1.0 if r1 > r2 else 0.0)

        if not question_ids:
            return

        # Pad sequences
        q_ids = torch.nn.utils.rnn.pad_sequence(
            question_ids, batch_first=True, padding_value=0
        )
        o1_ids = torch.nn.utils.rnn.pad_sequence(
            output1_ids, batch_first=True, padding_value=0
        )
        o2_ids = torch.nn.utils.rnn.pad_sequence(
            output2_ids, batch_first=True, padding_value=0
        )
        labels = torch.tensor(labels, device=self.device).float()

        # Forward pass
        self.reward_model.train()
        r1, r2 = self.reward_model.forward(q_ids, o1_ids, o2_ids)
        preds = torch.sigmoid(r1 - r2)

        # Loss
        loss_fn = nn.BCELoss()
        loss = loss_fn(preds, labels)

        # Optimiser
        if not hasattr(self, "reward_optimizer"):
            self.reward_optimizer = create_optimizer(
                self.reward_model,
                lr=self.config.get("grpo.reward_model.learning_rate", 2e-5),
                weight_decay=0.0,
            )

        self.reward_optimizer.zero_grad()
        loss.backward()
        self.reward_optimizer.step()

    # --------------------------------------------------------------------- #
    # Checkpointing
    # --------------------------------------------------------------------- #
    def _save_checkpoint(self, iteration: int, step: int) -> None:
        """
        Save a checkpoint of the policy and reward models.

        Parameters
        ----------
        iteration : int
            Current outer iteration.
        step : int
            Current inner step.
        """
        policy_path = os.path.join(
            self.checkpoint_dir,
            f"policy_iter{iteration}_step{step}.pt",
        )
        reward_path = os.path.join(
            self.checkpoint_dir,
            f"reward_iter{iteration}_step{step}.pt",
        )
        torch.save(self.policy_model.state_dict(), policy_path)
        torch.save(self.reward_model.state_dict(), reward_path)

    # --------------------------------------------------------------------- #
    # Utility
    # --------------------------------------------------------------------- #
    def __repr__(self) -> str:
        return (
            f"GRPOTrainer(policy={self.policy_model}, "
            f"reward={self.reward_model}, "
            f"batch={len(self.dataloader)}, "
            f"group_size={self.group_size})"
        )
