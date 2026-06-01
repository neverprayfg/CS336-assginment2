from __future__ import annotations

import torch
import torch.nn as nn
from einops import rearrange
from jaxtyping import Float, Int
from torch import Tensor

from cs336_basics.model import (
    BasicsTransformerLM,
    CausalMultiHeadSelfAttention,
    RotaryEmbedding,
    scaled_dot_product_attention,
)
from cs336_systems.flash_attention import FlashAttentionTriton


class FlashCausalMultiHeadSelfAttention(CausalMultiHeadSelfAttention):
    """Causal self-attention that uses the Triton FlashAttention kernel.

    This keeps the same parameter names as ``CausalMultiHeadSelfAttention``:
    ``q_proj``, ``k_proj``, ``v_proj``, and ``output_proj``. As a result, a
    checkpoint from ``BasicsTransformerLM`` can be loaded directly into
    ``FlashBasicsTransformerLM``.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        positional_encoder: RotaryEmbedding | None = None,
        *,
        fallback_to_pytorch: bool = True,
    ):
        super().__init__(d_model=d_model, num_heads=num_heads, positional_encoder=positional_encoder)
        self.fallback_to_pytorch = fallback_to_pytorch

    @classmethod
    def from_existing(
        cls,
        attention: CausalMultiHeadSelfAttention,
        *,
        fallback_to_pytorch: bool = True,
    ) -> "FlashCausalMultiHeadSelfAttention":
        """Create a Flash attention module that reuses an existing module's parameters."""

        flash_attention = cls(
            d_model=attention.d_model,
            num_heads=attention.num_heads,
            positional_encoder=attention.positional_encoder,
            fallback_to_pytorch=fallback_to_pytorch,
        )
        flash_attention.q_proj = attention.q_proj
        flash_attention.k_proj = attention.k_proj
        flash_attention.v_proj = attention.v_proj
        flash_attention.output_proj = attention.output_proj
        return flash_attention

    def forward(
        self,
        x: Float[Tensor, " ... seq d_model"],
        token_positions: Int[Tensor, " ... seq"] | None = None,
    ) -> Float[Tensor, " ... seq d_model"]:
        *batch_dims, sequence_length, d_model = x.size()
        assert d_model == self.d_model

        Q = self.q_proj(x)
        K = self.k_proj(x)
        V = self.v_proj(x)

        Q, K, V = (
            rearrange(X, "... seq (heads d) -> ... heads seq d", heads=self.num_heads)
            for X in (Q, K, V)
        )

        if self.positional_encoder is not None:
            if token_positions is not None:
                token_positions = rearrange(token_positions, "... seq -> ... 1 seq")
            Q = self.positional_encoder(Q, token_positions)
            K = self.positional_encoder(K, token_positions)

        if self.fallback_to_pytorch and not Q.is_cuda:
            iota = torch.arange(sequence_length, device=x.device)
            causal_mask = iota[:, None] >= iota[None, :]
            causal_mask = causal_mask.__getitem__((None,) * len(batch_dims) + (...,))
            attn_output = scaled_dot_product_attention(Q=Q, K=K, V=V, mask=causal_mask)
        else:
            attn_output = FlashAttentionTriton.apply(Q, K, V, True)

        attn_output = rearrange(attn_output, "... heads seq d_v -> ... seq (heads d_v)").contiguous()
        return self.output_proj(attn_output)


class FlashBasicsTransformerLM(BasicsTransformerLM):
    """A ``BasicsTransformerLM`` variant with Triton FlashAttention installed.

    Usage:
        ``model = FlashBasicsTransformerLM(**config)``

    Or, for an already-created base model:
        ``model = FlashBasicsTransformerLM.from_basics_model(base_model)``
    """

    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        d_model: int,
        num_layers: int,
        num_heads: int,
        d_ff: int,
        rope_theta: float | None = 10_000.0,
        *,
        fallback_to_pytorch: bool = True,
    ):
        super().__init__(
            vocab_size=vocab_size,
            context_length=context_length,
            d_model=d_model,
            num_layers=num_layers,
            num_heads=num_heads,
            d_ff=d_ff,
            rope_theta=rope_theta,
        )
        self.fallback_to_pytorch = fallback_to_pytorch
        self.replace_attention_kernels(fallback_to_pytorch=fallback_to_pytorch)

    def replace_attention_kernels(self, *, fallback_to_pytorch: bool = True) -> None:
        for layer in self.layers:
            layer.attn = FlashCausalMultiHeadSelfAttention.from_existing(
                layer.attn,
                fallback_to_pytorch=fallback_to_pytorch,
            )

    @classmethod
    def from_basics_model(
        cls,
        model: BasicsTransformerLM,
        *,
        fallback_to_pytorch: bool = True,
    ) -> "FlashBasicsTransformerLM":
        """Convert an existing ``BasicsTransformerLM`` instance in-place-style.

        The returned object reuses the original model's modules and parameters,
        so optimizer state should be rebuilt after conversion.
        """

        model.__class__ = cls
        model.fallback_to_pytorch = fallback_to_pytorch
        model.replace_attention_kernels(fallback_to_pytorch=fallback_to_pytorch)
        return model


def replace_attention_with_flash(
    model: nn.Module,
    *,
    fallback_to_pytorch: bool = True,
) -> nn.Module:
    """Replace ``CausalMultiHeadSelfAttention`` modules under ``model`` with Flash variants."""

    for name, child in model.named_children():
        if isinstance(child, FlashCausalMultiHeadSelfAttention):
            continue
        if isinstance(child, CausalMultiHeadSelfAttention):
            setattr(
                model,
                name,
                FlashCausalMultiHeadSelfAttention.from_existing(
                    child,
                    fallback_to_pytorch=fallback_to_pytorch,
                ),
            )
        else:
            replace_attention_with_flash(child, fallback_to_pytorch=fallback_to_pytorch)
    return model
