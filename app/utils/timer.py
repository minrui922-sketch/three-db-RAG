"""
Timing utility for measuring operation latency.
"""

import time
from contextlib import asynccontextmanager, contextmanager
from typing import Generator, Optional, Callable


class ResponseTimer:
    """Tracks elapsed time for a query operation."""

    def __init__(self):
        self._start = time.perf_counter()
        self._end: Optional[float] = None

    def stop(self) -> float:
        """Stop the timer and return elapsed milliseconds."""
        self._end = time.perf_counter()
        return self.elapsed_ms

    @property
    def elapsed_ms(self) -> float:
        """Get elapsed time in milliseconds."""
        end = self._end or time.perf_counter()
        return (end - self._start) * 1000


@contextmanager
def timer(on_stop: Optional[Callable[[float], None]] = None) -> Generator[ResponseTimer, None, None]:
    """Context manager for timing a code block.

    Args:
        on_stop: Optional callback receiving elapsed_ms when the block exits.

    Yields:
        ResponseTimer instance.

    Example:
        with timer(on_stop=lambda ms: logger.info(f"Took {ms:.0f}ms")) as t:
            result = do_work()
    """
    t = ResponseTimer()
    try:
        yield t
    finally:
        elapsed = t.stop()
        if on_stop:
            on_stop(elapsed)


@asynccontextmanager
async def async_timer(
    on_stop: Optional[Callable[[float], None]] = None,
):
    """Async version of timer context manager."""
    t = ResponseTimer()
    try:
        yield t
    finally:
        elapsed = t.stop()
        if on_stop:
            on_stop(elapsed)
