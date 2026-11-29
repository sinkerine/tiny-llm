from collections import deque
from typing import Any

import torch

from .generate import _release_kv_cache
from .kv_cache import BatchingKvCache


def _print_progress(
    requests: list["Request | None"],
    pending_prefill: "Request | None",
    queue_len: int,
    completed: int,
    total: int,
) -> None:
    active = sum(1 for r in requests if r is not None)
    pending = 1 if pending_prefill is not None else 0
    print(
        f"\ractive={active} pending={pending} queued={queue_len} "
        f"done={completed}/{total}",
        end="",
        flush=True,
    )


def _step(model, y: torch.Tensor, offsets: int | torch.Tensor, kv_cache) -> torch.Tensor:
    logits = model(y, offsets, kv_cache, logits_to_keep=1)
    return torch.argmax(logits[:, -1, :], dim=-1)


class Request:
    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        prompt: str,
        prefill_max_step: int = 128,
        prompt_idx: int = 0,
        max_seq_len: int | None = None,
    ):
        self.prompt_tokens = tokenizer.encode(prompt, add_special_tokens=False)
        if max_seq_len is not None and len(self.prompt_tokens) > max_seq_len:
            raise ValueError(
                f"Prompt length {len(self.prompt_tokens)} exceeds max_seq_len {max_seq_len}"
            )
        self.model = model
        self.tokenizer = tokenizer
        self.prompt = prompt
        self.prefill_max_step = prefill_max_step
        self.prompt_idx = prompt_idx
        self.max_seq_len = max_seq_len

        self.kv_cache = model.create_kv_cache()
        self.offset = 0
        self.is_prefill_done = False
        self.is_done = False
        self.next_token: int | None = None
        self.generated_tokens: list[int] = []
        if hasattr(tokenizer, "detokenizer") and hasattr(tokenizer, "_tokenizer"):
            self.detokenizer = type(tokenizer.detokenizer)(tokenizer._tokenizer)
        else:
            self.detokenizer = None

    def try_prefill(self):
        if self.is_prefill_done:
            raise ValueError("Prefill is already done")
        device = getattr(self.model, "device", torch.device("cpu"))
        start = self.offset
        end = min(start + self.prefill_max_step, len(self.prompt_tokens))
        chunk = self.prompt_tokens[start:end]
        y = torch.tensor([chunk], dtype=torch.long, device=device)
        token = int(_step(self.model, y, start, self.kv_cache)[0].item())
        for layer in self.kv_cache:
            layer.materialize()
        self.offset = end
        if self.offset >= len(self.prompt_tokens):
            self.is_prefill_done = True
            self.decode_done(token, update_offset=False)

    def decode_done(self, token: int, update_offset: bool = True):
        if update_offset:
            self.offset += 1
        if token == self.tokenizer.eos_token_id or (
            self.max_seq_len is not None and self.reaches_max_seq_len(self.max_seq_len)
        ):
            self.is_done = True
            return
        self.next_token = token
        self.generated_tokens.append(token)
        if self.detokenizer is not None:
            self.detokenizer.add_token(token)

    def text(self) -> str:
        if self.detokenizer is not None:
            return self.detokenizer.text
        return self.tokenizer.decode(self.generated_tokens, skip_special_tokens=True)

    def reaches_max_seq_len(self, max_seq_len: int) -> bool:
        return self.offset >= max_seq_len


def batch_generate(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    max_seq_len: int = 512,
    batch_size: int = 5,
    prefill_step: int = 128,
) -> list[tuple[int, str]]:
    device = getattr(model, "device", torch.device("cpu"))
    batch_kv_cache = [
        BatchingKvCache(batch_size, max_seq_len)
        for _ in range(model.num_hidden_layers)
    ]
    decode_requests: list[Request | None] = [None] * batch_size
    queue: deque[tuple[int, str]] = deque(enumerate(prompts))
    pending_prefill_request: Request | None = None
    results: list[tuple[int, str]] = []

    try:
        while queue or pending_prefill_request is not None or any(
            req is not None for req in decode_requests
        ):
            if pending_prefill_request is None and queue:
                prompt_idx, prompt = queue.popleft()
                pending_prefill_request = Request(
                    model,
                    tokenizer,
                    prompt,
                    prefill_max_step=prefill_step,
                    prompt_idx=prompt_idx,
                    max_seq_len=max_seq_len,
                )

            if pending_prefill_request is not None:
                if not pending_prefill_request.is_prefill_done:
                    pending_prefill_request.try_prefill()
                if pending_prefill_request.is_prefill_done:
                    if pending_prefill_request.is_done or pending_prefill_request.reaches_max_seq_len(
                        max_seq_len
                    ):
                        results.append(
                            (
                                pending_prefill_request.prompt_idx,
                                pending_prefill_request.text(),
                            )
                        )
                        _release_kv_cache(pending_prefill_request.kv_cache)
                        pending_prefill_request = None
                    else:
                        free_slot = next(
                            (i for i, req in enumerate(decode_requests) if req is None),
                            None,
                        )
                        if free_slot is not None:
                            for layer_batch, layer_req in zip(
                                batch_kv_cache, pending_prefill_request.kv_cache
                            ):
                                layer_batch.add_request(layer_req, free_slot)
                            decode_requests[free_slot] = pending_prefill_request
                            pending_prefill_request = None

            if any(req is not None for req in decode_requests):
                next_tokens = [
                    req.next_token if req is not None else 0 for req in decode_requests
                ]
                next_offsets = [
                    req.offset if req is not None else 0 for req in decode_requests
                ]
                y = torch.tensor(next_tokens, dtype=torch.long, device=device).reshape(
                    batch_size, 1
                )
                offsets = torch.tensor(next_offsets, dtype=torch.long, device=device)
                emitted = _step(model, y, offsets, batch_kv_cache)
                for i, req in enumerate(decode_requests):
                    if req is None:
                        continue
                    req.decode_done(int(emitted[i].item()))
                    if req.is_done or req.reaches_max_seq_len(max_seq_len):
                        for layer_batch in batch_kv_cache:
                            layer_batch.remove_request(i)
                        results.append((req.prompt_idx, req.text()))
                        decode_requests[i] = None

            _print_progress(
                decode_requests,
                pending_prefill_request,
                len(queue),
                len(results),
                len(prompts),
            )

        return results
    finally:
        released: set[int] = set()
        for layer_batch in batch_kv_cache:
            for i in range(layer_batch.max_active_requests):
                cache = layer_batch.kv_caches[i]
                if cache is not None:
                    released.add(id(cache))
                    layer_batch.remove_request(i)
        if pending_prefill_request is not None:
            for cache in pending_prefill_request.kv_cache:
                if id(cache) not in released:
                    released.add(id(cache))
                    cache.release()
