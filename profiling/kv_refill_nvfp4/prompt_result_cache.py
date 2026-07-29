"""Small, dependency-free cache for text-encoder inference results.

The cache key is the exact value, shape, and dtype of both token tensors.  Keeping
this helper free of PyTorch imports lets the lightweight study test suite exercise
the cache without importing the DreamZero serving stack.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from typing import Any


TensorValueKey = tuple[tuple[int, ...], str, bytes]
PromptKey = tuple[TensorValueKey, TensorValueKey]


def tensor_value_key(tensor: Any) -> TensorValueKey:
    """Return a collision-free, content-based key for a tensor-like object."""

    try:
        host = tensor.detach().to(device="cpu").contiguous()
        shape = tuple(int(dim) for dim in host.shape)
        dtype = str(host.dtype)
        raw = host.numpy().tobytes(order="C")
    except (AttributeError, TypeError) as exc:
        raise TypeError("prompt cache keys must be tensor-like objects") from exc
    return shape, dtype, raw


def prompt_value_key(input_ids: Any, attention_mask: Any) -> PromptKey:
    """Key a prompt by both token IDs and its attention mask."""

    return tensor_value_key(input_ids), tensor_value_key(attention_mask)


class PromptResultCache:
    """Bounded LRU cache for prompt-encoder outputs.

    Results are returned by identity.  In the serving path this preserves the exact
    GPU tensor produced by the original text encoder and avoids any recomputation or
    output conversion on a cache hit.
    """

    def __init__(self, max_entries: int = 8) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be at least 1")
        self.max_entries = max_entries
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self._entries: OrderedDict[PromptKey, Any] = OrderedDict()

    def __len__(self) -> int:
        return len(self._entries)

    def clear(self) -> None:
        self._entries.clear()

    def get_or_compute(
        self,
        input_ids: Any,
        attention_mask: Any,
        compute: Callable[[], Any],
    ) -> tuple[Any, bool]:
        """Return ``(result, hit)``; failed computations are never cached."""

        key = prompt_value_key(input_ids, attention_mask)
        try:
            result = self._entries.pop(key)
        except KeyError:
            self.misses += 1
            result = compute()
            if len(self._entries) >= self.max_entries:
                self._entries.popitem(last=False)
                self.evictions += 1
            self._entries[key] = result
            return result, False

        self.hits += 1
        self._entries[key] = result
        return result, True
