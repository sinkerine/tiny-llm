from dataclasses import dataclass
from typing import Optional

import torch

from .kv_cache import TinyKvCache


@dataclass
class PagedKvMetadata:
    key_pages: torch.Tensor
    value_pages: torch.Tensor
    block_table: torch.Tensor
    context_lens: torch.Tensor
    page_size: int
    mask: torch.Tensor | str | None = None


class TinyKvPagedPool:
    """Layer-local physical storage for paged KV."""

    def __init__(self, page_size: int = 128):
        assert page_size > 0
        self.page_size = page_size
        self._key_pages: torch.Tensor | None = None
        self._value_pages: torch.Tensor | None = None
        self.free_page_ids: list[int] = []
        self.used_page_ids: set[int] = set()
        self.num_allocated_pages = 0
        self.reused_page_allocations = 0
        self.storage_growths = 0
        self.copied_pages_on_growth = 0
        self.copied_bytes_on_growth = 0

    @property
    def key_pages(self) -> torch.Tensor | None:
        return None if self._key_pages is None else self._key_pages[: self.num_pages]

    @property
    def value_pages(self) -> torch.Tensor | None:
        return None if self._value_pages is None else self._value_pages[: self.num_pages]

    @property
    def capacity(self) -> int:
        return 0 if self._key_pages is None else self._key_pages.shape[0]

    @property
    def num_pages(self) -> int:
        return self.num_allocated_pages

    @property
    def num_free_pages(self) -> int:
        return len(self.free_page_ids)

    @property
    def storage_nbytes(self) -> int:
        if self._key_pages is None or self._value_pages is None:
            return 0
        return self._key_pages.nbytes + self._value_pages.nbytes

    def _validate_kv_chunk(self, key: torch.Tensor, value: torch.Tensor) -> tuple[int, int, int]:
        if key.ndim != 4 or value.ndim != 4:
            raise ValueError(
                f"Expected 4D key/value tensors [1, H, S, D], got {key.shape} and {value.shape}"
            )
        if key.shape != value.shape or key.shape[0] != 1:
            raise ValueError(
                f"Expected matching [1, H, S, D] key/value shapes, got {key.shape} and {value.shape}"
            )
        if key.dtype != value.dtype or key.dtype not in (torch.float32, torch.bfloat16):
            raise ValueError(
                f"Expected matching float32/bfloat16 dtypes, got {key.dtype} and {value.dtype}"
            )
        if key.device != value.device:
            raise ValueError(
                f"Key and value must be on the same device, got {key.device} and {value.device}"
            )
        _, num_heads, length, head_dim = key.shape
        if self._key_pages is not None:
            if (
                num_heads != self._key_pages.shape[1]
                or head_dim != self._key_pages.shape[3]
                or key.dtype != self._key_pages.dtype
                or key.device != self._key_pages.device
            ):
                raise ValueError(
                    "Key/value chunk shape, dtype, or device does not match existing pool storage"
                )
        return num_heads, length, head_dim

    def _ensure_storage(
        self,
        page_id: int,
        num_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        if self._key_pages is None:
            new_cap = 4
            while new_cap <= page_id:
                new_cap *= 2
            self._key_pages = torch.empty(
                (new_cap, num_heads, self.page_size, head_dim),
                dtype=dtype,
                device=device,
            )
            self._value_pages = torch.empty(
                (new_cap, num_heads, self.page_size, head_dim),
                dtype=dtype,
                device=device,
            )
            self.storage_growths += 1
            return

        if page_id < self.capacity:
            return

        old_cap = self.capacity
        new_cap = old_cap
        while new_cap <= page_id:
            new_cap *= 2
        new_k = torch.empty(
            (new_cap, num_heads, self.page_size, head_dim),
            dtype=dtype,
            device=device,
        )
        new_v = torch.empty(
            (new_cap, num_heads, self.page_size, head_dim),
            dtype=dtype,
            device=device,
        )
        pages_to_copy = min(old_cap, self.num_allocated_pages)
        new_k[:pages_to_copy] = self._key_pages[:pages_to_copy]
        new_v[:pages_to_copy] = self._value_pages[:pages_to_copy]
        self._key_pages = new_k
        self._value_pages = new_v
        self.storage_growths += 1
        self.copied_pages_on_growth += pages_to_copy
        self.copied_bytes_on_growth += (
            pages_to_copy
            * num_heads
            * self.page_size
            * head_dim
            * new_k.element_size()
            * 2
        )

    def allocate_page(self) -> int:
        if self.free_page_ids:
            page_id = self.free_page_ids.pop()
            self.reused_page_allocations += 1
        else:
            page_id = self.num_allocated_pages
            self.num_allocated_pages += 1
        self.used_page_ids.add(page_id)
        return page_id

    def read_page(self, page_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            self._key_pages is None
            or self._value_pages is None
            or not isinstance(page_id, int)
            or isinstance(page_id, bool)
            or page_id not in self.used_page_ids
            or page_id < 0
            or page_id >= self.capacity
        ):
            raise ValueError(f"Invalid or unallocated page_id: {page_id}")
        return self._key_pages[page_id], self._value_pages[page_id]

    def write_page_slice(
        self, page_id: int, start: int, key: torch.Tensor, value: torch.Tensor
    ) -> None:
        if (
            not isinstance(page_id, int)
            or isinstance(page_id, bool)
            or page_id not in self.used_page_ids
        ):
            raise ValueError(f"Page {page_id} is not allocated")
        if not isinstance(start, int) or isinstance(start, bool):
            raise ValueError(f"start must be an int, got {start!r}")
        num_heads, length, head_dim = self._validate_kv_chunk(key, value)
        if start < 0 or start + length > self.page_size:
            raise ValueError(
                f"Slice [{start}, {start + length}) out of bounds for page_size={self.page_size}"
            )
        self._ensure_storage(page_id, num_heads, head_dim, key.dtype, key.device)
        if length == 0:
            return
        if self._key_pages.is_cuda:
            from . import cuda_ops

            cuda_ops.paged_cache_update(
                self._key_pages, key.contiguous(), page_id, start
            )
            cuda_ops.paged_cache_update(
                self._value_pages, value.contiguous(), page_id, start
            )
        else:
            self._key_pages[page_id, :, start : start + length, :] = key[0]
            self._value_pages[page_id, :, start : start + length, :] = value[0]

    def free_page(self, page_id: int) -> None:
        if (
            not isinstance(page_id, int)
            or isinstance(page_id, bool)
            or page_id not in self.used_page_ids
        ):
            raise ValueError(f"Page {page_id} is not currently in use")
        self.used_page_ids.remove(page_id)
        self.free_page_ids.append(page_id)

    def snapshot(self) -> tuple:
        return (
            self._key_pages,
            self._value_pages,
            list(self.free_page_ids),
            set(self.used_page_ids),
            self.num_allocated_pages,
            self.reused_page_allocations,
            self.storage_growths,
            self.copied_pages_on_growth,
            self.copied_bytes_on_growth,
        )

    def restore(self, state: tuple) -> None:
        (
            self._key_pages,
            self._value_pages,
            free_page_ids,
            used_page_ids,
            self.num_allocated_pages,
            self.reused_page_allocations,
            self.storage_growths,
            self.copied_pages_on_growth,
            self.copied_bytes_on_growth,
        ) = state
        self.free_page_ids = list(free_page_ids)
        self.used_page_ids = set(used_page_ids)

    def reset(self) -> None:
        if self.used_page_ids:
            raise ValueError("Cannot reset pool while pages are still in use")
        self._key_pages = None
        self._value_pages = None
        self.free_page_ids.clear()
        self.num_allocated_pages = 0
        self.reused_page_allocations = 0
        self.storage_growths = 0
        self.copied_pages_on_growth = 0
        self.copied_bytes_on_growth = 0


class TinyKvPagedCache(TinyKvCache):
    """Request-and-layer-local K/V cache backed by a layer page pool."""

    def __init__(self, pool: TinyKvPagedPool):
        self.pool = pool
        self.page_size = self.pool.page_size
        self.page_ids: list[int] = []
        self.page_lens: list[int] = []
        self.offset = 0

    @property
    def num_pages(self) -> int:
        return len(self.page_ids)

    @property
    def key_values(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        if self.offset == 0:
            return None
        return self.gather_dense()

    def snapshot(self) -> tuple[list[int], list[int], int]:
        return (list(self.page_ids), list(self.page_lens), self.offset)

    def restore(self, state: tuple[list[int], list[int], int]) -> None:
        page_ids, page_lens, offset = state
        self.page_ids = list(page_ids)
        self.page_lens = list(page_lens)
        self.offset = offset

    def _device(self) -> torch.device:
        if self.pool._key_pages is not None:
            return self.pool._key_pages.device
        return torch.device("cpu")

    def _append_kv(self, key: torch.Tensor, value: torch.Tensor) -> None:
        self.pool._validate_kv_chunk(key, value)
        total_len = key.shape[2]
        if total_len == 0:
            return

        pool_state = self.pool.snapshot()
        cache_state = self.snapshot()
        try:
            pos = 0
            if self.page_ids and self.page_lens[-1] < self.page_size:
                start = self.page_lens[-1]
                take = min(total_len - pos, self.page_size - start)
                self.pool.write_page_slice(
                    self.page_ids[-1],
                    start,
                    key[:, :, pos : pos + take, :],
                    value[:, :, pos : pos + take, :],
                )
                self.page_lens[-1] += take
                pos += take

            while pos < total_len:
                take = min(total_len - pos, self.page_size)
                page_id = self.pool.allocate_page()
                self.pool.write_page_slice(
                    page_id,
                    0,
                    key[:, :, pos : pos + take, :],
                    value[:, :, pos : pos + take, :],
                )
                self.page_ids.append(page_id)
                self.page_lens.append(take)
                pos += take

            self.offset += total_len
        except Exception:
            self.restore(cache_state)
            self.pool.restore(pool_state)
            raise

    def gather_dense(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.offset == 0:
            raise ValueError("Cannot gather_dense from an empty TinyKvPagedCache")
        k_slices = []
        v_slices = []
        for page_id, page_len in zip(self.page_ids, self.page_lens):
            k_page, v_page = self.pool.read_page(page_id)
            k_slices.append(k_page[:, :page_len, :])
            v_slices.append(v_page[:, :page_len, :])
        keys = torch.cat(k_slices, dim=1).unsqueeze(0)
        values = torch.cat(v_slices, dim=1).unsqueeze(0)
        return keys, values

    def update_and_fetch(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        mask_length: int | None = None,
        mask: torch.Tensor | str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, int, Optional[torch.Tensor]]:
        self._append_kv(key, value)
        keys, values = self.gather_dense()
        return keys, values, self.offset, mask

    def block_table(self, max_pages: int | None = None) -> torch.Tensor:
        width = self.num_pages if max_pages is None else max_pages
        if not isinstance(width, int) or isinstance(width, bool) or width < self.num_pages:
            raise ValueError(
                f"max_pages ({max_pages}) must be >= num_pages ({self.num_pages})"
            )
        bt = torch.full((1, width), -1, dtype=torch.int32, device=self._device())
        if self.page_ids:
            bt[0, : self.num_pages] = torch.tensor(
                self.page_ids, dtype=torch.int32, device=self._device()
            )
        return bt

    def context_lens(self) -> torch.Tensor:
        return torch.tensor([self.offset], dtype=torch.int32, device=self._device())

    def paged_metadata(
        self, max_pages: int | None = None, mask: torch.Tensor | str | None = None
    ) -> PagedKvMetadata:
        key_pages = self.pool.key_pages
        value_pages = self.pool.value_pages
        if key_pages is None or value_pages is None:
            raise ValueError("Paged pool storage has not been initialized")
        return PagedKvMetadata(
            key_pages=key_pages,
            value_pages=value_pages,
            block_table=self.block_table(max_pages=max_pages),
            context_lens=self.context_lens(),
            page_size=self.page_size,
            mask=mask,
        )

    def update_and_fetch_paged(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        mask_length: int | None = None,
        mask: torch.Tensor | str | None = None,
    ) -> PagedKvMetadata:
        self._append_kv(key, value)
        return self.paged_metadata(mask=mask)

    def materialize(self) -> None:
        if self.pool._key_pages is not None and self.pool._key_pages.is_cuda:
            torch.cuda.synchronize(self.pool._key_pages.device)

    def rewind(self, n: int):
        if not isinstance(n, int) or isinstance(n, bool) or n < 0 or n > self.offset:
            raise ValueError(
                f"rewind length {n!r} must be an int in [0, {self.offset}]"
            )
        if n == 0:
            return
        if n == self.offset:
            self.release()
            return
        remaining = n
        while remaining > 0:
            last_len = self.page_lens[-1]
            if remaining >= last_len:
                remaining -= last_len
                self.page_lens.pop()
                page_id = self.page_ids.pop()
                self.pool.free_page(page_id)
            else:
                self.page_lens[-1] -= remaining
                remaining = 0
        self.offset -= n

    def release(self):
        for page_id in self.page_ids:
            self.pool.free_page(page_id)
        self.page_ids.clear()
        self.page_lens.clear()
        self.offset = 0
