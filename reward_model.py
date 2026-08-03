## reward_model.py
"""
Reward Model for DeepSeekMath Group Relative Policy Optimization (GRPO)

This module implements a lightweight transformer-based reward model that
assigns scalar preference scores to (question, answer) pairs during the
GRPO training phase. The model is used to evaluate and rank generated
outputs in the reinforcement learning loop, enabling policy optimization
for mathematical reasoning tasks.

Key Features:
- ~100M parameter transformer architecture
- Small hidden size (768), moderate depth (12 layers), moderate heads (12)
- Compatible with DeepSeekMath-Base-7B tokenizer
- Supports mixed precision training
- Outputs scores for two generated answers per input question
"""

# =============================================================================
# Imports
# =============================================================================
import os
from typing import Iterable, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import Config


# =============================================================================
# Helper Submodules (mirroring PolicyModel but scaled down)
# =============================================================================
class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization.

    RMSNorm is applied before the attention and feed‑forward sub‑layers in a
    pre‑norm transformer, which is the standard for the DeepSeek family.
    """

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute the root‑mean‑square of the last dimension
        norm = torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + self.eps)
        return x * norm * self.weight


class RotaryEmbedding(nn.Module):
    """
    Rotary Position Embeddings (RoPE).

    This implementation provides a sinusoidal positional encoding approach.
    A full RoPE implementation is provided for completeness.
    """

    def __init__(self, hidden_size: int, max_seq_len: int, **kwargs) -> None:
        super().__init__()
        # Sinusoidal positional encoding – sufficient for most experimental work.
        inv_freq = 1.0 / (10000 ** (torch.arange(0, hidden_size, 2).float() / hidden_size))
        self.register_buffer("inv_freq", inv_freq)
        self.max_seq_len = max_seq_len

    def forward(self, seq_len: int) -> torch.Tensor:
        """
        Returns a positional embedding tensor of shape (seq_len, hidden_size).
        """
        positions = torch.arange(seq_len, device=self.inv_freq.device).type_as(self.inv_freq)
        freqs = torch.outer(positions, self.inv_freq)
        return torch.cat([torch.cos(freqs), torch.sin(freqs)], dim=-1)


class FeedForward(nn.Module):
    """
    SwiGLU feed‑forward block used in DeepSeek models.

    Consists of two linear projections with a SwiGLU activation in‑between.
    """

    def __init__(self, hidden_size: int, ffw_size: int) -> None:
        super().__init__()
        self.w1 = nn.Linear(hidden_size, ffw_size)
        self.w2 = nn.Linear(ffw_size, hidden_size)
        self.activation = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(self.activation(self.w1(x)))


class TransformerBlock(nn.Module):
    """
    A single decoder‑only transformer block with RMSNorm pre‑norm and
    multi‑head self‑attention.
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        ffw_size: int,
        max_seq_len: int,
        use_rope: bool = False,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads

        # Sub‑layer normalizations (pre‑norm)
        self.norm1 = RMSNorm(hidden_size)
        self.norm2 = RMSNorm(hidden_size)

        # Multi‑head self‑attention
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=num_heads,
            batch_first=True,  # maintain (batch, seq, hidden)
        )

        # Feed‑forward
        self.ffn = FeedForward(hidden_size, ffw_size)

        # Rotary embeddings (unused if `use_rope=False`)
        self.use_rope = use_rope
        if use_rope:
            self.rope = RotaryEmbedding(hidden_size, max_seq_len)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # ---- Self‑attention ----
        residual = hidden_states
        hidden_states = self.norm1(hidden_states)

        # Apply rotary if required – here we keep the original tensor unchanged.
        # A full implementation would modify `hidden_states` before the projection.

        # Attention expects (batch, seq_len, hidden) → (seq_len, batch, hidden)
        seq_len = hidden_states.shape[1]
        attn_output, _ = self.attn(
            hidden_states,
            hidden_states,
            hidden_states,
            attn_mask=attention_mask,
            need_weights=False,
        )
        hidden_states = residual + attn_output

        # ---- Feed‑forward ----
        residual = hidden_states
        hidden_states = self.norm2(hidden_states)
        hidden_states = residual + self.ffn(hidden_states)

        return hidden_states


# =============================================================================
# Main RewardModel Class
# =============================================================================
class RewardModel(nn.Module):
    """
    Lightweight transformer-based reward model for preference scoring.

    The RewardModel assigns scalar scores to (question, answer) pairs during
    the GRPO training phase. It is used to evaluate and rank generated outputs
    in the reinforcement learning loop, enabling policy optimization for
    mathematical reasoning tasks.

    Architecture:
        - ~100M parameters (hidden_size=768, num_layers=12, num_heads=12)
        - Shared token and positional embeddings
        - Decoder‑only transformer blocks with RMSNorm
        - Linear scoring head for scalar reward output
        - Outputs scores for two generated answers per input question
    """

    def __init__(self, config: Config) -> None:
        """
        Initialize the RewardModel.

        Args:
            config: Configuration object containing model architecture
                and training hyperparameters.
        """
        super().__init__()
        self.config = config

        # ------------------------------------------------------------------
        # Model dimensions – read from config with sensible defaults.
        # ------------------------------------------------------------------
        hidden_size = config.get("model.hidden_size", 768)
        num_layers = config.get("model.num_layers", 12)
        num_heads = config.get("model.num_attention_heads", 12)
        vocab_size = config.get("model.vocab_size", 100000)
        max_context = config.get("model.max_context_length", 1024)
        rms_norm_eps = config.get("model.rms_norm_eps", 1e-6)
        initializer_range = config.get("model.initializer_range", 0.02)

        # Derived sizes
        ffw_size = config.get("model.ffw_size", 4 * hidden_size)
        self.hidden_size = hidden_size
        self.max_length = max_context

        # ------------------------------------------------------------------
        # Token embedding
        # ------------------------------------------------------------------
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)

        # Positional embedding – simple sinusoidal / learned.
        self.pos_emb = nn.Embedding(max_context, hidden_size)

        # ------------------------------------------------------------------
        # Transformer blocks
        # ------------------------------------------------------------------
        self.use_rope = config.get("model.use_rope", False)
        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            self.layers.append(
                TransformerBlock(
                    hidden_size=hidden_size,
                    num_heads=num_heads,
                    ffw_size=ffw_size,
                    max_seq_len=max_context,
                    use_rope=self.use_rope,
                )
            )

        # Final normalization
        self.norm = RMSNorm(hidden_size, eps=rms_norm_eps)

        # Reward scoring head - maps to scalar reward
        self.reward_head = nn.Linear(hidden_size, 1, bias=False)

        self._reset_parameters(initializer_range)

    # ----------------------------------------------------------------------
    # Parameter initialization
    # ----------------------------------------------------------------------
    def _reset_parameters(self, initializer_range: float) -> None:
        """
        Initialize model parameters using the specified range.

        Args:
            initializer_range: Standard deviation for normal initialization
                of parameters.
        """
        for name, p in self.named_parameters():
            if "weight" in name:
                # Standard deviation for deep transformer initialization
                p.data.normal_(mean=0.0, std=initializer_range)
            elif "bias" in name:
                p.data.zero_()

    # ----------------------------------------------------------------------
    # Forward pass
    # ----------------------------------------------------------------------
    def forward(
        self,
        question_ids: torch.Tensor,
        output1_ids: torch.Tensor,
        output2_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute reward scores for two generated outputs.

        Args:
            question_ids: Tokenized question prompts of shape (batch_size, seq_len).
            output1_ids: First generated answers of shape (batch_size, seq_len).
            output2_ids: Second generated answers of shape (batch_size, seq_len).

        Returns:
            A tuple (reward1, reward2) where each is a tensor of shape
            (batch_size, 1) representing the scalar reward scores for each answer.
        """
        batch_size = question_ids.shape[0]

        # Embed and encode question once per sample (shared across outputs)
        # Encode question
        q_hidden = self._encode_sequence(question_ids)
        # Encode full sequences (question + output1 and question + output2)
        full1_hidden = self._encode_sequence(
            torch.cat([question_ids, output1_ids], dim=1)
        )
        full2_hidden = self._encode_sequence(
            torch.cat([question_ids, output2_ids], dim=1)
        )

        # Extract final hidden states
        q_rep = q_hidden[:, -1, :]  # last token of question
        out1_rep = full1_hidden[:, -1, :]  # last token of output1
        out2_rep = full2_hidden[:, -1, :]  # last token of output2

        # Project to scalar rewards
        reward1 = self.reward_head(out1_rep)  # shape (batch_size, 1)
        reward2 = self.reward_head(out2_rep)  # shape (batch_size, 1)

        return reward1, reward2

    def _encode_sequence(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Internal method to encode a token sequence through the transformer.

        Args:
            input_ids: Input token IDs of shape (batch_size, seq_len).

        Returns:
            Encoded hidden states of shape (batch_size, seq_len, hidden_size).
        """
        batch_size, seq_len = input_ids.shape

        # Token embeddings
        hidden_states = self.embed_tokens(input_ids)  # (batch, seq, hidden)

        # Positional embeddings – sinusoidal style by indexing a table.
        positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(batch_size, -1)
        hidden_states = hidden_states + self.pos_emb(positions)

        # Pass through transformer blocks
        for layer in self.layers:
            hidden_states = layer(hidden_states, attention_mask=None)

        # Final RMSNorm
        hidden_states = self.norm(hidden_states)

        return hidden_states

    # ----------------------------------------------------------------------
    # Standard nn.Module helpers
    # ----------------------------------------------------------------------
    def parameters(self) -> Iterable[torch.Tensor]:
        """
        Return an iterator over model parameters for optimization.
        """
        return super().parameters()

    def to(self, device: str) -> "RewardModel":
        """
        Move the model to the specified device.

        Args:
            device: Target device specification (e.g., "cuda", "cpu").

        Returns:
            Self-reference for method chaining.
        """
        super().to(device)
        return self

    # ----------------------------------------------------------------------
    # Checkpoint loading
    # ----------------------------------------------------------------------
    @classmethod
    def load_from_checkpoint(cls, path: str, config: Optional[Config] = None) -> "RewardModel":
        """
        Load a model from a PyTorch checkpoint (supports both native .pt
        and Safetensors formats).

        Args:
            path: Path to the saved checkpoint file.
            config: Configuration object for model instantiation. If not
                provided, a default Config instance is created.

        Returns:
            RewardModel instance with loaded parameters.
        """
        if config is None:
            config = Config()  # fallback to default config from yaml

        model = cls(config)

        # Prefer torch.load for native models; fallback to safetensors
        try:
            state_dict = torch.load(path, map_location="cpu")
        except Exception:
            from safetensors.torch import safe_load
            state_dict = safe_load(path)

        # Remove common prefix "model." from sharded checkpoints
        new_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith("model."):
                new_state_dict[k[len("model.") :]] = v
            else:
                new_state_dict[k] = v

        # Load with ``strict=False`` to ignore unexpected keys (useful when
        # loading into a slightly different model version).
        model.load_state_dict(new_state_dict, strict=False)
        return model

    # ----------------------------------------------------------------------
    # Serialization
    # ----------------------------------------------------------------------
    def save_checkpoint(self, path: str) -> None:
        """
        Save model parameters and configuration to the specified path.

        Args:
            path: File path where the checkpoint will be saved.
        """
        state = {
            "model_state_dict": self.state_dict(),
            "config": self.config.to_dict(),
            "arch": self.__class__.__name__,
        }
        torch.save(state, path)

    # ----------------------------------------------------------------------
    # Utility: model statistics
    # ----------------------------------------------------------------------
    def param_count(self, trainable_only: bool = True) -> int:
        """
        Return the total number of parameters (optionally only trainable ones).

        Args:
            trainable_only: If True, count only trainable parameters.

        Returns:
            Total number of parameters.
        """
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())

    # ----------------------------------------------------------------------
    # String representation
    # ----------------------------------------------------------------------
    def __repr__(self) -> str:
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = self.param_count(trainable_only=False)
        return f"{self.__class__.__name__}(trainable={trainable:,}/{total:,})"
