from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import torch

from .attention import causal_mask

if TYPE_CHECKING:
    from .paged_kv_cache import PagedKvMetadata


class TinyKvCache(ABC):
    @abstractmethod
    def update_and_fetch(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        mask_length: int | None = None,
        mask: torch.Tensor | str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, int, torch.Tensor | str | None]:
        """
        Update the key-value cache and fetch the updated key-value cache.

        Args:
            key: The key to update the cache with.
            value: The value to update the cache with.
            mask_length: The length of the mask (only used in batching mode)
            mask: The mask to use (only used in batching mode)

        Returns:
            The updated keys, updated values, sequence length, and mask. On
            On Week 2 Day 1, the mask is passed through unchanged. Week 3 Day 1
            uses the sequence length and mask to construct a dense batch.
        """

    def release(self):
        pass

    def materialize(self):
        """Evaluate owned K/V storage without changing its logical layout."""
        pass

    def update_and_fetch_paged(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        mask_length: int | None = None,
        mask: torch.Tensor | str | None = None,
    ) -> "PagedKvMetadata":
        pass

    def rewind(self, n: int):
        pass


class TinyKvFullCache(TinyKvCache):
    def __init__(self, capacity: int | None = None):
        if capacity is not None and (
            not isinstance(capacity, int) or isinstance(capacity, bool) or capacity < 0
        ):
            raise ValueError("capacity must be a non-negative integer or None")
        self.key_values = None
        self.offset = 0
        self.capacity = capacity
        self.logical_copy_bytes = 0
        self.physical_growth_copy_bytes = 0
        self.slice_write_bytes = 0
        self.growth_copy_bytes = 0

    @property
    def uses_capacity(self) -> bool:
        return self.capacity is not None

    def _logical_key_values(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return only initialized tokens, never the unused physical tail."""
        if self.key_values is None:
            raise ValueError("KV empty")
        k_buf, v_buf = self.key_values
        return (
            k_buf[:, :, : self.offset, :],
            v_buf[:, :, : self.offset, :],
        )

    def update_and_fetch(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        mask_length: int | None = None,
        mask: torch.Tensor | str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, int, torch.Tensor | str | None]:
        if self.capacity is None:
            self.offset += key.shape[2]
            if not self.key_values:
                self.key_values = (key, value)
                return (key, value, self.offset, mask)
            old_keys, old_values = self.key_values
            copied_bytes = (
                old_keys.numel() * old_keys.element_size()
                + old_values.numel() * old_values.element_size()
            )
            self.logical_copy_bytes += copied_bytes
            self.physical_growth_copy_bytes += copied_bytes
            self.growth_copy_bytes += copied_bytes
            new_keys = torch.cat((old_keys, key), dim=2)
            new_values = torch.cat((old_values, value), dim=2)
            self.key_values = (new_keys, new_values)
            return (new_keys, new_values, self.offset, mask)

        start = self.offset
        B, Hkv, seq_len, D = key.shape
        end = start + seq_len
        if end > self.capacity:
            raise ValueError("capacity")
        if self.key_values is None:
            self.key_values = (
                torch.empty(
                    (B, Hkv, self.capacity, D), dtype=key.dtype, device=key.device
                ),
                torch.empty(
                    (B, Hkv, self.capacity, D), dtype=value.dtype, device=value.device
                ),
            )
        k_buf, v_buf = self.key_values
        k_buf[:, :, start:end, :] = key
        v_buf[:, :, start:end, :] = value
        self.slice_write_bytes += (
            key.numel() * key.element_size() + value.numel() * key.element_size()
        )
        self.offset = end
        return (
            k_buf[:, :, : self.offset, :],
            v_buf[:, :, : self.offset, :],
            self.offset,
            mask,
        )

    def materialize(self):
        if self.key_values is not None and self.key_values[0].is_cuda:
            torch.cuda.synchronize(self.key_values[0].device)

    def reset(self):
        """Reset logical length while retaining bounded physical storage."""
        self.offset = 0
        if self.capacity is None:
            self.key_values = None

    def rewind(self, n: int):
        if not isinstance(n, int) or isinstance(n, bool) or n < 0 or n > self.offset:
            raise ValueError(
                f"rewind length {n!r} must be an int in [0, {self.offset}]"
            )
        if n == 0:
            return
        if self.key_values is None:
            raise ValueError("empty")
        self.offset -= n
        if self.capacity is None:
            if self.offset == 0:
                self.key_values = None
            else:
                k, v = self.key_values
                self.key_values = (
                    k[:, :, : self.offset, :],
                    v[:, :, : self.offset, :],
                )

    def release(self):
        self.key_values = None
        self.offset = 0


class BatchingKvCache(TinyKvCache):
    def __init__(self, max_active_requests: int, max_seq_len: int | None = None):
        self.max_active_requests = max_active_requests
        self.max_seq_len = max_seq_len
        self.kv_caches: list[TinyKvCache | None] = [None] * max_active_requests
        self.HD = None
        self.last_batch_bytes = 0
        self.staging_copy_bytes = 0

    def update_and_fetch(
        self,
        keys: torch.Tensor,
        values: torch.Tensor,
        mask_length: int | None = None,
        mask: torch.Tensor | str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, int | None, torch.Tensor | None]:
        B, H, L_in, D = keys.shape
        if B != self.max_active_requests:
            raise ValueError(
                f"Expected batch size {self.max_active_requests}, got {B}"
            )
        L = L_in if mask_length is None else mask_length

        updated: list[tuple[int, torch.Tensor, torch.Tensor, int]] = []
        max_s = 0
        for i, slot_cache in enumerate(self.kv_caches):
            if slot_cache is None:
                continue
            k_i, v_i, s_i, _ = slot_cache.update_and_fetch(
                keys[i : i + 1], values[i : i + 1]
            )
            updated.append((i, k_i, v_i, s_i))
            if s_i > max_s:
                max_s = s_i

        batched_keys = torch.zeros(
            (B, H, max_s, D), dtype=keys.dtype, device=keys.device
        )
        batched_values = torch.zeros(
            (B, H, max_s, D), dtype=values.dtype, device=values.device
        )
        batched_mask = torch.full(
            (B, 1, L, max_s), -torch.inf, dtype=keys.dtype, device=keys.device
        )

        copied = 0
        for i, k_i, v_i, s_i in updated:
            start = max_s - s_i
            batched_keys[i, :, start:max_s, :] = k_i[0]
            batched_values[i, :, start:max_s, :] = v_i[0]
            batched_mask[i, 0, :, start:max_s] = causal_mask(
                L, s_i, dtype=keys.dtype
            ).to(device=keys.device)
            copied += k_i.nbytes + v_i.nbytes

        self.HD = (H, D)
        self.last_batch_bytes = batched_keys.nbytes + batched_values.nbytes
        self.staging_copy_bytes += copied
        return batched_keys, batched_values, None, batched_mask

    def update_and_fetch_paged(
        self,
        keys: torch.Tensor,
        values: torch.Tensor,
        mask_length: int | None = None,
        mask: torch.Tensor | str | None = None,
    ) -> "PagedKvMetadata":
        from .paged_kv_cache import PagedKvMetadata, TinyKvPagedCache

        if keys.ndim != 4 or values.ndim != 4 or keys.shape != values.shape:
            raise ValueError(
                f"Expected matching 4D [B, H, L, D] tensors, got {keys.shape} and {values.shape}"
            )
        B, H, _, D = keys.shape
        if B != self.max_active_requests:
            raise ValueError(
                f"Expected batch size {self.max_active_requests}, got {B}"
            )

        active: list[tuple[int, TinyKvPagedCache]] = []
        pool = None
        for i, slot_cache in enumerate(self.kv_caches):
            if slot_cache is None:
                continue
            if not isinstance(slot_cache, TinyKvPagedCache):
                raise ValueError(
                    f"Slot {i} cache is {type(slot_cache).__name__}, expected TinyKvPagedCache"
                )
            if pool is None:
                pool = slot_cache.pool
            elif slot_cache.pool is not pool:
                raise ValueError("All active paged caches in a batch must share one pool")
            active.append((i, slot_cache))

        if pool is None:
            raise ValueError("BatchingKvCache has no active requests")

        for i, _ in active:
            pool._validate_kv_chunk(keys[i : i + 1], values[i : i + 1])

        pool_state = pool.snapshot()
        cache_states = [(slot_cache, slot_cache.snapshot()) for _, slot_cache in active]
        try:
            for i, slot_cache in active:
                slot_cache.update_and_fetch_paged(
                    keys[i : i + 1],
                    values[i : i + 1],
                    mask_length=mask_length,
                    mask=mask,
                )
        except Exception:
            for slot_cache, state in cache_states:
                slot_cache.restore(state)
            pool.restore(pool_state)
            raise

        key_pages = pool.key_pages
        value_pages = pool.value_pages
        if key_pages is None or value_pages is None:
            raise ValueError("Paged pool storage has not been initialized")

        device = key_pages.device
        max_pages = max(slot_cache.num_pages for _, slot_cache in active)
        block_table = torch.full(
            (B, max_pages), -1, dtype=torch.int32, device=device
        )
        context_lens = torch.zeros((B,), dtype=torch.int32, device=device)
        for i, slot_cache in active:
            if slot_cache.page_ids:
                block_table[i, : slot_cache.num_pages] = torch.tensor(
                    slot_cache.page_ids, dtype=torch.int32, device=device
                )
            context_lens[i] = slot_cache.offset

        self.HD = (H, D)
        return PagedKvMetadata(
            key_pages=key_pages,
            value_pages=value_pages,
            block_table=block_table,
            context_lens=context_lens,
            page_size=pool.page_size,
            mask=mask,
        )

    def add_request(self, prefilled: TinyKvCache, id: int):
        if id < 0 or id >= self.max_active_requests:
            raise IndexError(f"request slot {id} out of range")
        if self.kv_caches[id] is not None:
            raise ValueError(f"request slot {id} is already occupied")
        self.kv_caches[id] = prefilled

    def remove_request(self, id: int):
        if id < 0 or id >= self.max_active_requests:
            raise IndexError(f"request slot {id} out of range")
        cache = self.kv_caches[id]
        if cache is not None:
            cache.release()
        self.kv_caches[id] = None

    def release(self):
        for i in range(self.max_active_requests):
            self.remove_request(i)
