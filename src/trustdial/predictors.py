"""Simple forecasters of the window maximum (ML predictors arrive in Week 4)."""

from __future__ import annotations

from typing import Iterable, Iterator, Optional

from .instances import Instance


def previous_window_max(instances: Iterable[Instance]) -> Iterator[tuple[Instance, Optional[float]]]:
    """Pair each instance with the previous instance's maximum price, the
    prediction used by Sun et al. (2021). The first instance gets ``None``."""
    prev = None
    for inst in instances:
        yield inst, prev
        prev = inst.opt
