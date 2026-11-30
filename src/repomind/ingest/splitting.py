"""Split an oversized line range into parts that fit a character budget.

The splitter is language-agnostic. Each chunker tells it *where* it is OK to
start a new part via `break_cost`: {line_number: cost}. Lower cost = better
place to cut. For Python the cost is syntax-tree depth (cutting before a
top-level statement of a function body beats cutting inside a nested `if`);
for Markdown it is paragraph boundaries. Lines missing from the map (e.g. the
middle of a multi-line string) are never chosen unless there is no other way.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence


def split_range(
    line_lengths: Sequence[int],
    start: int,
    end: int,
    max_chars: int,
    break_cost: Mapping[int, float],
) -> list[tuple[int, int]]:
    cum = [0]
    for ln in range(start, end + 1):
        cum.append(cum[-1] + line_lengths[ln])

    def size(a: int, b: int) -> int:
        return cum[b - start + 1] - cum[a - start]

    parts: list[tuple[int, int]] = []
    s = start
    while size(s, end) > max_chars:
        # Furthest e such that lines s..e still fit.
        e = s
        while e < end and size(s, e + 1) <= max_chars:
            e += 1
        # A new part may start at any b in (s, e+1]. Prefer the cheapest break
        # among those that leave the current part at least half full (avoids
        # tiny fragments); among equal costs, take the latest.
        best = fallback = None
        for b in range(s + 1, e + 2):
            c = break_cost.get(b)
            if c is None:
                continue
            cand = (c, -b)
            if size(s, b - 1) >= max_chars / 2:
                if best is None or cand < best:
                    best = cand
            elif fallback is None or cand < fallback:
                fallback = cand
        choice = best or fallback
        b = -choice[1] if choice else e + 1  # last resort: hard cut
        parts.append((s, b - 1))
        s = b
    parts.append((s, end))
    return parts
