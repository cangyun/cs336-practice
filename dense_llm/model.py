"""Pre-RMSNorm decoder with interleaved RoPE, causal GQA, and SwiGLU."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


class RMSNorm(nn.Module):
    def __init__(self, width, epsilon):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.epsilon = epsilon

    def forward(self, hidden):
        fp32 = hidden.float()
        scale = torch.rsqrt(fp32.square().mean(dim=-1, keepdim=True) + self.epsilon)
        return (fp32 * scale * self.weight).to(hidden.dtype)


def rotary(hidden, cos, sin):
    even, odd = hidden[..., ::2], hidden[..., 1::2]
    return torch.stack((even * cos - odd * sin, odd * cos + even * sin), dim=-1).flatten(-2)


class Attention(nn.Module):
    def __init__(self, width, heads, kv_heads, head_dim):
        super().__init__()
        self.heads, self.kv_heads, self.head_dim = heads, kv_heads, head_dim
        self.q_proj = nn.Linear(width, heads * head_dim, bias=False)
        self.k_proj = nn.Linear(width, kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(width, kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(heads * head_dim, width, bias=False)

    def forward(self, hidden, cos, sin, *, cache=None, positions=None, mask=None):
        batch, length, width = hidden.shape
        query = self.q_proj(hidden).view(batch, length, self.heads, self.head_dim).transpose(1, 2)
        key = self.k_proj(hidden).view(batch, length, self.kv_heads, self.head_dim).transpose(1, 2)
        value = self.v_proj(hidden).view(batch, length, self.kv_heads, self.head_dim).transpose(1, 2)
        query = rotary(query, cos, sin)
        key = rotary(key, cos, sin)
        if cache is not None:
            keys, values = cache
            if positions is None:
                keys[:, :, :length].copy_(key)
                values[:, :, :length].copy_(value)
            else:
                rows = torch.arange(batch, device=hidden.device)
                keys[rows, :, positions] = key.squeeze(2)
                values[rows, :, positions] = value.squeeze(2)
                key, value = keys, values
        attention = F.scaled_dot_product_attention(
            query, key, value, attn_mask=mask, is_causal=mask is None, enable_gqa=self.heads != self.kv_heads
        )
        return self.o_proj(attention.transpose(1, 2).reshape(batch, length, width))


class SwiGLU(nn.Module):
    def __init__(self, width, intermediate_size):
        super().__init__()
        self.gate = nn.Linear(width, intermediate_size, bias=False)
        self.up = nn.Linear(width, intermediate_size, bias=False)
        self.down = nn.Linear(intermediate_size, width, bias=False)

    def forward(self, hidden):
        return self.down(F.silu(self.gate(hidden)) * self.up(hidden))


class DecoderBlock(nn.Module):
    def __init__(self, settings):
        super().__init__()
        width = settings["hidden_size"]
        epsilon = settings["rmsnorm_eps"]
        self.attention_norm = RMSNorm(width, epsilon)
        self.attention = Attention(width, settings["num_attention_heads"],
                                   settings["num_key_value_heads"], settings["head_dim"])
        self.ffn_norm = RMSNorm(width, epsilon)
        self.ffn = SwiGLU(width, settings["intermediate_size"])

    def forward(self, hidden, cos, sin, *, cache=None, positions=None, mask=None):
        hidden = hidden + self.attention(self.attention_norm(hidden), cos, sin, cache=cache, positions=positions, mask=mask)
        return hidden + self.ffn(self.ffn_norm(hidden))


class DenseDecoder(nn.Module):
    def __init__(self, settings, *, checkpoint_blocks=False):
        super().__init__()
        width = settings["hidden_size"]
        head_dim = settings["head_dim"]
        heads = settings["num_attention_heads"]
        kv_heads = settings["num_key_value_heads"]
        if min(width, head_dim, heads, kv_heads) <= 0 or width != heads * head_dim or heads % kv_heads:
            raise ValueError("Model width and attention head counts are incompatible")
        if settings["rotary_dim"] != head_dim or head_dim % 2:
            raise ValueError("Use full-head, even-dimensional interleaved RoPE")
        if (
            settings["architecture"] != "dense_decoder_only"
            or settings["attention"] != "causal_sdpa"
            or settings["ffn"] != "swiglu"
            or settings["norm"] != "pre_rmsnorm"
            or settings["rope_layout"] != "interleaved"
            or not settings["tie_word_embeddings"]
            or not settings["final_norm"]
            or settings["linear_bias"]
            or settings["qk_norm"]
            or settings["dropout"] != 0
        ):
            raise ValueError("This decoder supports the configured tied, bias-free Pre-RMSNorm recipe")

        self.max_length = settings["max_sequence_length"]
        self.checkpoint_blocks = checkpoint_blocks
        self.embedding = nn.Embedding(settings["vocab_size"], width)
        self.blocks = nn.ModuleList(DecoderBlock(settings) for _ in range(settings["num_layers"]))
        self.final_norm = RMSNorm(width, settings["rmsnorm_eps"])
        frequency = settings["rope_theta"] ** (
            -torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim
        )
        positions = torch.arange(self.max_length, dtype=torch.float32)
        angles = torch.outer(positions, frequency)
        self.register_buffer("rope_cos", angles.cos(), persistent=False)
        self.register_buffer("rope_sin", angles.sin(), persistent=False)

        std = settings["init_std"]
        residual_std = std / math.sqrt(2 * len(self.blocks)) if settings["scale_residual_projections_by_depth"] else std
        nn.init.normal_(self.embedding.weight, std=std)
        for block in self.blocks:
            for projection in (block.attention.q_proj, block.attention.k_proj, block.attention.v_proj,
                               block.ffn.gate, block.ffn.up):
                nn.init.normal_(projection.weight, std=std)
            for projection in (block.attention.o_proj, block.ffn.down):
                nn.init.normal_(projection.weight, std=residual_std)

        parameters = sum(weight.numel() for weight in self.parameters())
        if parameters != settings["expected_parameter_count"]:
            raise ValueError(f"Config expects {settings['expected_parameter_count']:,} parameters, got {parameters:,}")

    def allocate_kv_cache(self, batch_size, capacity):
        """Allocate GQA keys and values for one inference batch."""
        if batch_size < 1 or not 1 <= capacity <= self.max_length:
            raise ValueError("Invalid KV cache dimensions")
        weight = self.embedding.weight
        return tuple(
            weight.new_zeros((2, batch_size, block.attention.kv_heads, capacity, block.attention.head_dim))
            for block in self.blocks
        )

    def forward(self, token_ids, *, logit_positions=None, kv_cache=None, positions=None):
        if token_ids.ndim != 2 or not 1 <= token_ids.size(1) <= self.max_length:
            raise ValueError("Expected a batch of non-empty token sequences within the context limit")
        hidden = self.embedding(token_ids)
        if torch.is_autocast_enabled(hidden.device.type):
            hidden = hidden.to(torch.get_autocast_dtype(hidden.device.type))
        length = token_ids.size(1)
        mask = None
        if positions is None:
            cos, sin = self.rope_cos[:length], self.rope_sin[:length]
        else:
            if kv_cache is None or length != 1 or positions.shape != (token_ids.size(0),):
                raise ValueError("Cached decoding requires one token and one absolute position per row")
            cos, sin = self.rope_cos[positions, None, None], self.rope_sin[positions, None, None]
            # Right-padded prompts have different valid lengths. Each row exposes its own prefix.
            capacity = kv_cache[0].size(-2)
            mask = torch.arange(capacity, device=hidden.device) <= positions[:, None, None, None]
        cos, sin = cos.to(hidden.dtype), sin.to(hidden.dtype)
        for index, block in enumerate(self.blocks):
            if self.training and self.checkpoint_blocks:
                hidden = checkpoint(block, hidden, cos, sin, use_reentrant=False, preserve_rng_state=False)
            else:
                cache = None if kv_cache is None else kv_cache[index]
                hidden = block(hidden, cos, sin, cache=cache, positions=positions, mask=mask)
        if logit_positions is not None:
            hidden = hidden[logit_positions]
        return F.linear(self.final_norm(hidden), self.embedding.weight)
