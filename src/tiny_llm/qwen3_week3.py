from typing import Any

import torch

from .attention import paged_attention
from .basics import linear
from .kv_cache import TinyKvCache
from .paged_kv_cache import TinyKvPagedCache, TinyKvPagedPool
from .quantize import QuantizedWeights, quantized_linear
from .quantized_embedding import QuantizedEmbedding
from .week2_kernels import FastRMSNorm, FastRoPE, swiglu


def is_qwen3_moe_sparse_layer(config: Any, layer_idx: int) -> bool:
    return (
        getattr(config, "num_experts", 0) > 0
        and layer_idx not in getattr(config, "mlp_only_layers", [])
        and (layer_idx + 1) % getattr(config, "decoder_sparse_step", 1) == 0
    )


def _project(x: torch.Tensor, w: torch.Tensor | QuantizedWeights) -> torch.Tensor:
    if isinstance(w, QuantizedWeights):
        return quantized_linear(x, w)
    return linear(x, w)


class Qwen3MultiHeadAttention:
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        wq: torch.Tensor | QuantizedWeights,
        wk: torch.Tensor | QuantizedWeights,
        wv: torch.Tensor | QuantizedWeights,
        wo: torch.Tensor | QuantizedWeights,
        q_norm: torch.Tensor,
        k_norm: torch.Tensor,
        max_seq_len: int = 32768,
        theta: int = 1000000,
        rms_norm_eps: float = 1e-5,
        use_paged_attention: bool = True,
    ):
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.rms_norm_eps = rms_norm_eps
        self.wq = wq
        self.wk = wk
        self.wv = wv
        self.wo = wo
        self.q_norm = FastRMSNorm(head_dim, q_norm, eps=rms_norm_eps)
        self.k_norm = FastRMSNorm(head_dim, k_norm, eps=rms_norm_eps)
        self.rope = FastRoPE(head_dim, max_seq_len, theta)
        self.use_paged_attention = use_paged_attention

    def __call__(
        self,
        x: torch.Tensor,
        offsets: int | list[int] | torch.Tensor,
        cache: TinyKvCache,
        mask: torch.Tensor | str | None = None,
    ) -> torch.Tensor:
        B, L, _ = x.shape
        q = _project(x, self.wq).reshape(B, L, self.num_heads, self.head_dim)
        k = _project(x, self.wk).reshape(B, L, self.num_kv_heads, self.head_dim)
        v = _project(x, self.wv).reshape(B, L, self.num_kv_heads, self.head_dim)

        q = self.q_norm(q)
        k = self.k_norm(k)
        q = self.rope(q, offsets)
        k = self.rope(k, offsets)

        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        if self.use_paged_attention:
            if not hasattr(cache, "update_and_fetch_paged"):
                raise TypeError(
                    "Qwen3ModelWeek3 with paged attention requires a paged KV cache"
                )
            meta = cache.update_and_fetch_paged(k, v, mask_length=L, mask=mask)
            out = paged_attention(
                q,
                meta.key_pages,
                meta.value_pages,
                meta.block_table,
                meta.context_lens,
                meta.page_size,
                mask=meta.mask,
            )
        else:
            keys, values, _, mask = cache.update_and_fetch(
                k, v, mask_length=L, mask=mask
            )
            S = keys.shape[2]
            attention_mask = mask
            if isinstance(mask, str) and mask == "causal":
                off = int(offsets) if isinstance(offsets, int) else int(offsets[0])
                query_pos = torch.arange(off, L + off, device=q.device)
                key_pos = torch.arange(0, S, device=k.device)
                attention_mask = key_pos[None, :] <= query_pos[:, None]
            out = torch.nn.functional.scaled_dot_product_attention(
                q,
                keys,
                values,
                attn_mask=attention_mask,
                is_causal=False,
                dropout_p=0.0,
                enable_gqa=True,
            )
        out = (
            out.transpose(1, 2)
            .reshape(B, L, self.num_heads * self.head_dim)
            .to(dtype=x.dtype)
        )
        return _project(out, self.wo)


class Qwen3MLP:
    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        w_gate: torch.Tensor | QuantizedWeights,
        w_up: torch.Tensor | QuantizedWeights,
        w_down: torch.Tensor | QuantizedWeights,
    ):
        self.w_gate = w_gate
        self.w_up = w_up
        self.w_down = w_down

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        gate = _project(x, self.w_gate)
        up = _project(x, self.w_up)
        return _project(swiglu(gate, up), self.w_down)


class Qwen3TransformerBlock:
    def __init__(
        self,
        num_attention_heads: int,
        num_kv_heads: int,
        hidden_size: int,
        head_dim: int,
        intermediate_size: int,
        rms_norm_eps: float,
        wq: torch.Tensor | QuantizedWeights,
        wk: torch.Tensor | QuantizedWeights,
        wv: torch.Tensor | QuantizedWeights,
        wo: torch.Tensor | QuantizedWeights,
        q_norm: torch.Tensor,
        k_norm: torch.Tensor,
        w_gate: torch.Tensor | QuantizedWeights,
        w_up: torch.Tensor | QuantizedWeights,
        w_down: torch.Tensor | QuantizedWeights,
        w_input_layernorm: torch.Tensor,
        w_post_attention_layernorm: torch.Tensor,
        max_seq_len: int = 32768,
        theta: int = 1000000,
        use_paged_attention: bool = True,
    ):
        self.input_layernorm = FastRMSNorm(hidden_size, w_input_layernorm, rms_norm_eps)
        self.post_attention_layernorm = FastRMSNorm(
            hidden_size, w_post_attention_layernorm, rms_norm_eps
        )
        self.self_attn = Qwen3MultiHeadAttention(
            hidden_size,
            num_attention_heads,
            num_kv_heads,
            head_dim,
            wq,
            wk,
            wv,
            wo,
            q_norm,
            k_norm,
            max_seq_len=max_seq_len,
            theta=theta,
            rms_norm_eps=rms_norm_eps,
            use_paged_attention=use_paged_attention,
        )
        self.mlp = Qwen3MLP(hidden_size, intermediate_size, w_gate, w_up, w_down)

    def __call__(
        self,
        x: torch.Tensor,
        offset: int | list[int] | torch.Tensor,
        cache: TinyKvCache,
        mask: torch.Tensor | str | None = None,
    ) -> torch.Tensor:
        residual = x
        x = self.input_layernorm(x)
        x = self.self_attn(x, offset, cache, mask)
        x = x + residual

        post_residual = x
        x = self.post_attention_layernorm(x)
        x = self.mlp(x)
        x = x + post_residual
        return x


class Qwen3ModelWeek3:
    def __init__(
        self,
        hf_model: Any,
        page_size: int = 128,
        enable_paged_attention: bool = True,
        use_torch_quantized_linear: bool = False,
    ):
        config = hf_model.config
        self.num_hidden_layers = config.num_hidden_layers
        self.page_size = page_size
        self.enable_paged_attention = enable_paged_attention
        self.device = hf_model.model.embed_tokens.weight.device

        def pack_weight(layer: Any) -> QuantizedWeights:
            return QuantizedWeights.from_layer(
                layer,
                use_simdgroup_matmul=True,
                use_torch_quantized_linear=use_torch_quantized_linear,
            )

        self.embedding = QuantizedEmbedding(
            config.vocab_size,
            config.hidden_size,
            pack_weight(hf_model.model.embed_tokens),
        )
        self.norm = FastRMSNorm(
            config.hidden_size, hf_model.model.norm.weight, config.rms_norm_eps
        )
        self.page_pools = [
            TinyKvPagedPool(page_size=page_size)
            for _ in range(config.num_hidden_layers)
        ]
        self.layers_inner = []
        for layer in hf_model.model.layers:
            self.layers_inner.append(
                Qwen3TransformerBlock(
                    config.num_attention_heads,
                    config.num_key_value_heads,
                    config.hidden_size,
                    config.head_dim,
                    config.intermediate_size,
                    config.rms_norm_eps,
                    pack_weight(layer.self_attn.q_proj),
                    pack_weight(layer.self_attn.k_proj),
                    pack_weight(layer.self_attn.v_proj),
                    pack_weight(layer.self_attn.o_proj),
                    layer.self_attn.q_norm.weight,
                    layer.self_attn.k_norm.weight,
                    pack_weight(layer.mlp.gate_proj),
                    pack_weight(layer.mlp.up_proj),
                    pack_weight(layer.mlp.down_proj),
                    layer.input_layernorm.weight,
                    layer.post_attention_layernorm.weight,
                    max_seq_len=config.max_position_embeddings,
                    theta=config.rope_theta,
                    use_paged_attention=enable_paged_attention,
                )
            )
        self.tie_word_embeddings = config.tie_word_embeddings
        if not config.tie_word_embeddings:
            self.lm_head_weight = pack_weight(hf_model.lm_head)

    def create_kv_cache(self) -> list[TinyKvCache]:
        return [TinyKvPagedCache(pool) for pool in self.page_pools]

    def __call__(
        self,
        inputs: torch.Tensor,
        offset: int | list[int] | torch.Tensor,
        cache: list[TinyKvCache],
        logits_to_keep: int | None = None,
    ) -> torch.Tensor:
        x = self.embedding(inputs)
        if isinstance(offset, int):
            for c in cache:
                if hasattr(c, "offset") and c.offset != offset:
                    raise ValueError("offset not match")
        for layer, c in zip(self.layers_inner, cache):
            x = layer(x, offset, c, mask="causal")
        if logits_to_keep is not None and logits_to_keep > 0:
            x = x[:, -logits_to_keep:, :]
        x = self.norm(x)
        if self.tie_word_embeddings:
            return self.embedding.as_linear(x)
        return _project(x, self.lm_head_weight)
