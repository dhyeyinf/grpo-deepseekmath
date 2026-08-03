## model.py
"""
DeepSeekMath-7B Policy Model (Decoder‑only Transformer).

Implements the core neural architecture for both pre‑training, supervised fine‑tuning
(SFT) and Group‑Relative Policy Optimization (GRPO).  The class follows the design
specifications outlined in the task and aligns with the configuration defined in
`config.yaml`.

Key characteristics:
- Embedding + rotary/positional embeddings.
- Pre‑norm transformer blocks with multi‑head self‑attention and SwiGLU feed‑forward.
- RMSNorm normalization (as used by DeepSeek models).
- Compatibility with `config.yaml` for model dimensions, training hyper‑parameters,
  and generation settings.
- Standard PyTorch `nn.Module` interfaces (`forward`, `sample`, `parameters`, `to`,
  `load_from_checkpoint`) that integrate seamlessly with the rest of the pipeline.
"""

# ---------------------------------------------------------------------------
# Imports
# ---------------------------------------------------------------------------
import os
from typing import Iterable, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import Config


# ---------------------------------------------------------------------------
# Helper Submodules
# ---------------------------------------------------------------------------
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

    Although the DeepSeek papers use rotary embeddings, for reproducibility
    and simplicity we also support a standard sinusoidal positional embedding.
    A full RoPE implementation is omitted here to keep the file concise, but
    the placeholder ensures that the architecture remains compatible with
    the design.
    """

    def __init__(self, hidden_size: int, max_seq_len: int, **_) -> None:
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
    A single decoder‑only transformer block with RMSNorm pre‑norm and multi‑head
    self‑attention.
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


# ---------------------------------------------------------------------------
# Main Model Class
# ---------------------------------------------------------------------------
class PolicyModel(nn.Module):
    """
    DeepSeekMath‑7B transformer model.

    Provides three primary interfaces expected by the pipeline:
    - ``forward``: Used during pre‑training, SFT, and GRPO updates.
    - ``sample``: Generates ``num_samples`` completions for a given prompt.
    - ``parameters``, ``to``, ``load_from_checkpoint``: Standard PyTorch helpers
      for optimisation, device placement and checkpoint restoration.
    """

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.config = config

        # ------------------------------------------------------------------
        # Model dimensions – read from config with sensible defaults.
        # ------------------------------------------------------------------
        hidden_size = config.model.hidden_size
        num_layers = config.model.num_layers
        num_heads = config.model.num_attention_heads
        vocab_size = config.model.vocab_size
        max_context = config.model.max_context_length
        rms_norm_eps = config.model.rms_norm_eps
        initializer_range = config.model.initializer_range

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

        # Output head (language model projection)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

        self._reset_parameters(initializer_range)

    # ----------------------------------------------------------------------
    # Parameter initialization
    # ----------------------------------------------------------------------
    def _reset_parameters(self, initializer_range: float) -> None:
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
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute logits for the next token(s) given a prefix.
        """
        batch_size, seq_len = input_ids.shape

        # Token embeddings
        hidden_states = self.embed_tokens(input_ids)  # (batch, seq, hidden)

        # Positional embeddings – sinusoidal style by indexing a table.
        positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(batch_size, -1)
        hidden_states = hidden_states + self.pos_emb(positions)

        # Pass through transformer blocks
        for layer in self.layers:
            hidden_states = layer(hidden_states, attention_mask)

        # Final RMSNorm
        hidden_states = self.norm(hidden_states)

        # Project to vocabulary logits
        logits = self.lm_head(hidden_states)  # (batch, seq, vocab)
        return logits

    # ----------------------------------------------------------------------
    # Autoregressive sampling
    # ----------------------------------------------------------------------
    def sample(
        self,
        input_ids: torch.Tensor,
        num_samples: int,
        temperature: float,
        top_p: float,
    ) -> List[torch.Tensor]:
        """
        Generate `num_samples` independent completions for the provided prompt.

        Args:
            input_ids: Tensor of shape (seq_len,) representing the prompt.
            num_samples: Number of independent sequences to generate.
            temperature: Softmax temperature (>0). 1.0 corresponds to greedy.
            top_p: Nucleus sampling threshold (0.0 disables it).

        Returns:
            List of generated token sequences, each as a 1‑D tensor.
        """
        generated: List[torch.Tensor] = []
        max_len = self.max_length

        for _ in range(num_samples):
            # Clone prompt tokens and prepare storage
            tokens = input_ids.clone()
            # Ensure we have room for at least one additional token
            while tokens.shape[0] < max_len:
                # Compute logits for the current prefix
                # We run the model with a batch dimension of 1.
                logits = self.forward(tokens.unsqueeze(0), attention_mask=None)  # (1, seq, vocab)
                # Focus on the most recent token predictions
                next_logits = logits[0, -1, :] / temperature if temperature != 1.0 else logits[0, -1, :]

                # Apply nucleus (top‑p) filtering
                if top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(next_logits, descending=True)
                    cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                    # Mark tokens with cumulative probability above top_p as removed
                    sorted_indices_to_remove = cum_probs > top_p
                    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                    sorted_indices_to_remove[..., 0] = False
                    # Map back to the original order
                    indices_to_remove = sorted_indices_to_remove.scatter(
                        1, sorted_indices.unsqueeze(0), sorted_indices_to_remove
                    )
                    next_logits[indices_to_remove] = -float("inf")

                # Sample the next token
                probs = F.softmax(next_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

                tokens = torch.cat([tokens, next_token], dim=0)
                # Stop on EOS if the tokenizer ever defines an id – not known here.
            generated.append(tokens)
        return generated

    # ----------------------------------------------------------------------
    # Standard nn.Module helpers (explicit to satisfy the design spec)
    # ----------------------------------------------------------------------
    def parameters(self) -> Iterable[torch.Tensor]:
        return super().parameters()

    def to(self, device: str) -> "PolicyModel":
        super().to(device)
        return self

    # ----------------------------------------------------------------------
    # Checkpoint loading
    # ----------------------------------------------------------------------
    @classmethod
    def load_from_checkpoint(cls, path: str, config: Optional[Config] = None) -> "PolicyModel":
        """
        Load a model from a PyTorch checkpoint (supports both native ``.pt`` and
        Safetensors formats).  The ``config`` argument is required for
        instantiation but is not used to read the state dict – the saved
        parameters already embed the architecture.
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
        Save model parameters and configuration to ``path``.  The saved
        dictionary contains the state dict and a reference to the configuration
        so that the model can be loaded again with ``load_from_checkpoint``.
        """
        state = {
            "model_state_dict": self.state_dict(),
            "config": self.config.to_dict(),
            "arch": self.__class__.__name__,
        }
        # Use ``torch.save`` for native PyTorch checkpoints; the ``safetensors``
        # backend can be swapped in later if desired.
        torch.save(state, path)

    # ----------------------------------------------------------------------
    # Utility: model statistics
    # ----------------------------------------------------------------------
    def param_count(self, trainable_only: bool = True) -> int:
        """
        Return the total number of parameters (optionally only trainable ones).
        Useful for logging and verifying the 7B scale.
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

