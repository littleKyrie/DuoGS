# Bound resident CPU data by entry count; zero capacity disables caching.

from collections import OrderedDict


class BoundedCache:
    """Entry-bounded CPU cache. A zero capacity explicitly disables caching."""

    def __init__(self, capacity):
        if capacity < 0:
            raise ValueError("Cache capacity must be nonnegative")
        self.capacity = int(capacity)
        self._items = OrderedDict()

    def get(self, key):
        if key not in self._items:
            return None

        # Promote cache hits so eviction retains recently used entries.
        self._items.move_to_end(key)
        return self._items[key]

    def put(self, key, value):
        if not self.capacity:
            return value
        self._items[key] = value
        self._items.move_to_end(key)

        # Evict the oldest entries instead of retaining the full sequence.
        while len(self._items) > self.capacity:
            self._items.popitem(last=False)
        return value

    def clear(self):
        self._items.clear()

    def __len__(self):
        return len(self._items)
