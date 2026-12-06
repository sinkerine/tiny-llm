import torch
from .basics import softmax, linear


def scaled_dot_product_attention_simple(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scale: float | None = None,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    if scale is None:
        scale = 1 / query.shape[-1] ** 0.5
    scores = torch.einsum("...qd , ...kd -> ...qk", query, key) * scale
    if mask is not None:
        scores += mask
    attention = softmax(scores, -1)
    return torch.einsum("...qk , ...kd -> ...qd", attention, value)


class SimpleMultiHeadAttention:
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        wq: torch.Tensor,
        wk: torch.Tensor,
        wv: torch.Tensor,
        wo: torch.Tensor,
    ):
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.wq = wq
        self.wk = wk
        self.wv = wv
        self.wo = wo
    def make_head(self, dim: torch.Tensor, weight:torch.Tensor):
        x = linear(dim, weight)
        x = x.reshape(*x.shape[:-1], self.num_heads, self.head_dim)
        x = x.transpose(1,2)
        return x

    def __call__(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q = self.make_head(query, self.wq)
        k = self.make_head(key, self.wk)
        v = self.make_head(value, self.wv)
        attention = scaled_dot_product_attention_simple(q, k ,v, scale=None,mask=mask)
        output = attention.transpose(1,2)
        output = output.reshape(*output.shape[:-2], self.num_heads * self.head_dim)
        return linear(output, self.wo)


def causal_mask(L: int, S: int, dtype: torch.dtype) -> torch.Tensor:
    if L > S:
        raise ValueError("Causal attention requires S >= L")
    q_tbl = torch.arange(L).unsqueeze(1)
    k_tbl = torch.arange(S).unsqueeze(0)
    limit_tbl = q_tbl + (S-L)
    mask = k_tbl <= limit_tbl
    return torch.where(mask, 0.0, -torch.inf).to(dtype)


def scaled_dot_product_attention_grouped(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scale: float | None = None,
    mask: torch.Tensor | str | None = None,
) -> torch.Tensor:
    batch_shape = query.shape[:-3]
    H_q, L, D = query.shape[-3:]
    H, S, _ = key.shape[-3:]

    assert H_q % H == 0
    n_repeats = H_q // H

    q = query.reshape(*batch_shape, H, n_repeats, L, D)
    k = key.unsqueeze(-3)
    v = value.unsqueeze(-3)

    if scale is None:
        scale = 1 / D ** 0.5
    qk = torch.einsum("...ld,...sd->...ls", q, k) * scale
    if isinstance(mask, torch.Tensor):
        mask = mask.expand(*batch_shape, H_q, L, S)
        qk += mask.reshape(*batch_shape, H, n_repeats, L, S)
    elif isinstance(mask, str) and mask == "causal":
        qk += causal_mask(L,S,query.dtype).to(device=query.device)
    attention = softmax(qk, -1) @ v
    return attention.reshape(*batch_shape, H_q, L, D)


def paged_attention(
    query: torch.Tensor,
    key_pages: torch.Tensor,
    value_pages: torch.Tensor,
    block_table: torch.Tensor,
    context_lens: torch.Tensor,
    page_size: int,
    scale: float | None = None,
    mask: torch.Tensor | str | None = None,
) -> torch.Tensor:
    """Attend to paged K/V storage without reconstructing a dense cache.

    Week 3 Day 4 owns the correctness-first decode and long-prefill paths for
    both float32 and BF16. Day 5 optimizes the same public boundary.
    """
    if page_size <= 0:
        raise ValueError("page_size must be positive")
    if mask is None:
        causal = False
    elif isinstance(mask, str) and mask == "causal":
        causal = True
    else:
        raise ValueError("paged_attention only supports mask=None or mask='causal'")

    if (
        query.ndim != 4
        or key_pages.ndim != 4
        or value_pages.shape != key_pages.shape
        or block_table.ndim != 2
        or context_lens.ndim != 1
    ):
        raise ValueError("invalid paged_attention tensor ranks or shapes")

    B, _H_q, L, D = query.shape
    num_pages = key_pages.shape[0]
    max_pages = block_table.shape[1]
    if (
        key_pages.shape[2] != page_size
        or block_table.shape[0] != B
        or context_lens.shape[0] != B
    ):
        raise ValueError("mismatched batch size or page_size in paged_attention")

    ctx_list = context_lens.tolist()
    table_list = block_table.tolist()
    seen_pages: set[int] = set()
    for b, ctx_len in enumerate(ctx_list):
        if ctx_len < 0:
            raise ValueError(f"negative context_len {ctx_len} at batch {b}")
        if ctx_len > 0 and ctx_len < L:
            raise ValueError(
                f"active context_len {ctx_len} is shorter than query length {L}"
            )
        live_pages = (ctx_len + page_size - 1) // page_size
        if live_pages > max_pages:
            raise ValueError(
                f"context_len {ctx_len} requires {live_pages} pages, "
                f"exceeding block_table width {max_pages}"
            )
        row = table_list[b]
        for pid in row[:live_pages]:
            if pid < 0 or pid >= num_pages:
                raise ValueError(f"live page id {pid} out of range [0, {num_pages})")
            if pid in seen_pages:
                raise ValueError(f"duplicate live page id {pid} in block_table")
            seen_pages.add(pid)
        for pad in row[live_pages:]:
            if pad != -1:
                raise ValueError(
                    f"non-live block_table entry must be -1, got {pad}"
                )

    if scale is None:
        scale = 1.0 / (D**0.5)

    from . import cuda_ops

    return cuda_ops.paged_attention(
        query.contiguous(),
        key_pages.contiguous(),
        value_pages.contiguous(),
        block_table.contiguous(),
        context_lens.contiguous(),
        page_size,
        scale,
        causal,
    )
