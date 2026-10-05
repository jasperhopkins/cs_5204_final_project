"""Approach E: next-step prediction from the session's step sequence.

An n-gram (Markov) model over step tokens -- the profile keys of approach C, such as
``llm:<model>`` or ``bash:python -m unittest``. Counts are shared across sessions;
each session keeps its own history. Prediction backs off from the longest context
that has been seen at least ``min_support`` times down to the unigram.

For text-based agents the LLM's ``finish_reason`` is always ``stop``, so this is the
only signal for *which* tool comes next. Since LLM and tool steps alternate, the most
useful query is :meth:`NextStepModel.predict_next_matching`: the next tool step,
predicted when the previous tool step finishes, a whole LLM call ahead of dispatch.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence


class NextStepModel:
    def __init__(self, order: int = 2, min_support: int = 1) -> None:
        self.order = order
        self.min_support = min_support
        self.counts: dict[tuple[str, ...], Counter[str]] = {}

    def update(self, history: Sequence[str], token: str) -> None:
        """Count ``token`` after each suffix of ``history`` up to ``order`` long."""
        for k in range(min(self.order, len(history)) + 1):
            ctx = tuple(history[len(history) - k :]) if k else ()
            self.counts.setdefault(ctx, Counter())[token] += 1

    def predict(self, history: Sequence[str]) -> tuple[str, float] | None:
        """Most likely next token and its probability under the longest usable context."""
        for k in range(min(self.order, len(history)), -1, -1):
            c = self.counts.get(tuple(history[len(history) - k :]) if k else ())
            if c and c.total() >= self.min_support:
                token, n = c.most_common(1)[0]
                return token, n / c.total()
        return None

    def predict_next_matching(
        self, history: Sequence[str], match: Callable[[str], bool], max_hops: int = 3
    ) -> tuple[str, float, int] | None:
        """The next token satisfying ``match``, following the most likely path.

        Returns (token, path probability, hops), where hops=1 means the very next step.
        """
        hist, prob = list(history), 1.0
        for hop in range(1, max_hops + 1):
            nxt = self.predict(hist)
            if nxt is None:
                return None
            token, p = nxt
            prob *= p
            if match(token):
                return token, prob, hop
            hist.append(token)
        return None
