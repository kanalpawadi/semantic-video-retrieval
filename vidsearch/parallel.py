"""Run work at the same time without changing the order of the results."""
import queue
import threading
from collections import deque


def ordered_map(pool, function, items, ahead):
    """Like map(), with up to `ahead` calls running at once. Without a pool it is map()."""
    if pool is None:
        yield from map(function, items)
        return
    waiting = deque()
    for item in items:
        waiting.append(pool.submit(function, item))
        if len(waiting) >= ahead:
            yield waiting.popleft().result()
    while waiting:
        yield waiting.popleft().result()


def in_background(items, ahead):
    """Start producing items in a thread, at most `ahead` early, and return an iterator."""
    buffer = queue.Queue(ahead)
    end = object()

    def produce():
        try:
            for item in items:
                buffer.put((item, None))
            buffer.put((end, None))
        except BaseException as error:  # handed to the reader, which raises it
            buffer.put((end, error))

    def read():
        while True:
            item, error = buffer.get()
            if error is not None:
                raise error
            if item is end:
                return
            yield item

    threading.Thread(target=produce, daemon=True).start()
    return read()
