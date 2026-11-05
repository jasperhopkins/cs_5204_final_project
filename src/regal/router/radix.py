"""Approximate prefix index of what each inference worker holds in its KV cache.

This is the data structure behind SGLang's cache-aware router (sgl-router): one radix
tree over request *text*, shared by all workers ("tenants"). Every node records which
tenants have been sent that prefix and when. The router never sees the workers' real
KV caches; it assumes a worker still holds what it was last sent, and bounds each
tenant's share of the tree (``max_chars``) to roughly that worker's KV capacity, evicting
the tenant's least recently used leaves, as the worker's own cache would.

Text, not tokens: the router doesn't tokenize, and a prefix match on text implies one on
tokens for the same model and chat template. Edges are compressed and compared with
``str.startswith``, so a lookup costs O(depth · log edge) C-level comparisons rather
than one Python step per character.

Invariant: a tenant present at a node is present at every ancestor (inserts mark the
whole path; eviction removes a tenant leaf-first). So any tenant at the deepest matched
node holds the whole matched prefix.
"""

from __future__ import annotations

import heapq
import time
from collections.abc import Callable, Collection, Hashable
from dataclasses import dataclass, field

Tenant = Hashable


@dataclass(eq=False, slots=True)
class _Node:
    text: str = ""  # edge label from the parent
    parent: _Node | None = None
    children: dict[str, _Node] = field(default_factory=dict)  # first char -> child
    tenants: dict[Tenant, float] = field(default_factory=dict)  # tenant -> last access


def _common_prefix(text: str, start: int, edge: str) -> int:
    """Length of the common prefix of ``text[start:]`` and ``edge``."""
    if text.startswith(edge, start):
        return len(edge)
    lo, hi = 0, min(len(edge), len(text) - start)  # lo matches; hi+1.. don't
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if text.startswith(edge[:mid], start):
            lo = mid
        else:
            hi = mid - 1
    return lo


class RadixTree:
    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self.root = _Node()
        self.clock = clock
        self.sizes: dict[Tenant, int] = {}  # characters attributed to each tenant

    def insert(self, text: str, tenant: Tenant) -> None:
        """Record that ``tenant`` was sent ``text`` (and so now caches it)."""
        now = self.clock()
        node, i = self.root, 0
        self._touch(node, tenant, now)
        while i < len(text):
            child = node.children.get(text[i])
            if child is None:
                leaf = _Node(text[i:], node)
                node.children[text[i]] = leaf
                self._touch(leaf, tenant, now)
                return
            n = _common_prefix(text, i, child.text)
            if n < len(child.text):
                child = self._split(child, n)
            self._touch(child, tenant, now)
            node, i = child, i + n

    def match(
        self, text: str, allowed: Collection[Tenant] | None = None
    ) -> tuple[int, Tenant | None]:
        """Longest prefix of ``text`` held by an ``allowed`` tenant (all if None), and
        the tenant that used it most recently. Read-only."""
        node, i = self.root, 0
        best: tuple[int, Tenant | None] = (0, None)
        while i < len(text):
            child = node.children.get(text[i])
            if child is None:
                break
            holders = self._holders(child, allowed)
            if not holders:
                break
            n = _common_prefix(text, i, child.text)
            i += n
            best = (i, max(holders, key=holders.get))
            if n < len(child.text):
                break
            node = child
        return best

    def evict(self, tenant: Tenant, max_chars: int) -> int:
        """Drop ``tenant``'s least recently used leaves until it holds at most
        ``max_chars``. Returns the characters evicted."""
        size = self.sizes.get(tenant, 0)
        if size <= max_chars:
            return 0
        heap = [(n.tenants[tenant], id(n), n) for n in self._tenant_leaves(tenant)]
        heapq.heapify(heap)
        freed = 0
        while heap and size - freed > max_chars:
            _, _, node = heapq.heappop(heap)
            freed += self._drop(node, tenant)
            parent = node.parent
            if (
                parent is not None
                and parent is not self.root
                and tenant in parent.tenants
                and not any(tenant in c.tenants for c in parent.children.values())
            ):
                heapq.heappush(heap, (parent.tenants[tenant], id(parent), parent))
        return freed

    def remove_tenant(self, tenant: Tenant) -> None:
        """Forget a worker entirely (it left the pool or restarted with a cold cache)."""
        stack = [self.root]
        nodes = []
        while stack:
            node = stack.pop()
            if tenant in node.tenants:
                nodes.append(node)
                stack.extend(node.children.values())
        for node in reversed(nodes):  # children before parents
            self._drop(node, tenant)
        self.root.tenants.pop(tenant, None)
        self.sizes.pop(tenant, None)

    # --- internals ----------------------------------------------------------------------

    def _holders(self, node: _Node, allowed: Collection[Tenant] | None) -> dict[Tenant, float]:
        if allowed is None:
            return node.tenants
        return {t: ts for t, ts in node.tenants.items() if t in allowed}

    def _touch(self, node: _Node, tenant: Tenant, now: float) -> None:
        if tenant not in node.tenants:
            self.sizes[tenant] = self.sizes.get(tenant, 0) + len(node.text)
        node.tenants[tenant] = now

    def _split(self, child: _Node, n: int) -> _Node:
        """Split ``child``'s edge after ``n`` characters; returns the new upper node."""
        parent = child.parent
        upper = _Node(child.text[:n], parent, {}, dict(child.tenants))
        parent.children[child.text[0]] = upper
        child.text = child.text[n:]
        child.parent = upper
        upper.children[child.text[0]] = child
        return upper  # sizes unchanged: the same characters, now on two edges

    def _tenant_leaves(self, tenant: Tenant) -> list[_Node]:
        out, stack = [], [self.root]
        while stack:
            node = stack.pop()
            kids = [c for c in node.children.values() if tenant in c.tenants]
            if not kids and node is not self.root:
                out.append(node)
            stack.extend(kids)
        return out

    def _drop(self, node: _Node, tenant: Tenant) -> int:
        if node.tenants.pop(tenant, None) is None:
            return 0
        self.sizes[tenant] -= len(node.text)
        if not node.tenants and not node.children and node.parent is not None:
            del node.parent.children[node.text[0]]
        return len(node.text)
