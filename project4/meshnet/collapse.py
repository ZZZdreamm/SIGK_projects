"""Edge-collapse engine for (possibly non-manifold) triangle meshes.

The compressing network does not move vertices - it decides WHICH edges of the
QEM mesh to collapse and WHERE the merged vertex goes (one endpoint or the
midpoint). This module executes those decisions safely:

* validity of a collapse (a, b) -> p:
    - link condition: N(a) & N(b) must only contain vertices opposite to the edge
      (otherwise the collapse creates non-manifold edges / duplicate faces),
    - no fold-over: every surviving face around a and b keeps its orientation
      (normal turns by less than `max_turn_deg`),
* rounds: the cheapest valid collapses whose 1-rings do not overlap are applied
  together, so costs computed for the state before the round stay valid.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import trimesh

OPTIONS = ("to_a", "to_b", "mid")   # where the merged vertex goes


@dataclass
class CollapseMesh:
    V: np.ndarray                      # (n, 3) float64
    F: np.ndarray                      # (m, 3) int64 - rows of dead faces are kept
    alive: np.ndarray                  # (m,) bool
    inc: list = field(default_factory=list)   # vertex -> set of alive face ids

    @classmethod
    def from_trimesh(cls, mesh: trimesh.Trimesh) -> "CollapseMesh":
        V = np.array(mesh.vertices, dtype=np.float64)
        F = np.array(mesh.faces, dtype=np.int64)
        inc = [set() for _ in range(len(V))]
        for i, f in enumerate(F):
            for v in f:
                inc[v].add(i)
        return cls(V, F, np.ones(len(F), bool), inc)

    # ------------------------------------------------------------------ views
    @property
    def n_faces(self) -> int:
        return int(self.alive.sum())

    def copy(self) -> "CollapseMesh":
        return CollapseMesh(self.V.copy(), self.F.copy(), self.alive.copy(),
                            [set(s) for s in self.inc])

    def compact(self):
        """(compact trimesh, remap) - remap[old vertex id] = new id or -1."""
        F = self.F[self.alive]
        used = np.unique(F)
        remap = -np.ones(len(self.V), np.int64)
        remap[used] = np.arange(len(used))
        return trimesh.Trimesh(self.V[used], remap[F], process=False), remap

    def to_trimesh(self) -> trimesh.Trimesh:
        """Compact copy (unreferenced vertices removed, face order kept)."""
        return self.compact()[0]

    def edges(self) -> np.ndarray:
        """Unique undirected edges (E, 2) with a < b."""
        F = self.F[self.alive]
        e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
        e.sort(axis=1)
        return np.unique(e, axis=0)

    def neighbors(self, v: int) -> set:
        out = set()
        for f in self.inc[v]:
            out.update(self.F[f].tolist())
        out.discard(v)
        return out

    # ------------------------------------------------------------- validity
    def can_collapse(self, a: int, b: int, p: np.ndarray, max_turn_deg: float = 75.0) -> bool:
        shared = self.inc[a] & self.inc[b]
        if not shared:
            return False
        opposite = set()
        for f in shared:
            opposite.update(self.F[f].tolist())
        opposite -= {a, b}
        if (self.neighbors(a) & self.neighbors(b)) - opposite:
            return False                      # link condition
        cos_min = np.cos(np.radians(max_turn_deg))
        for f in (self.inc[a] | self.inc[b]) - shared:
            tri = self.V[self.F[f]]
            new = tri.copy()
            idx = self.F[f]
            new[(idx == a) | (idx == b)] = p
            n0 = np.cross(tri[1] - tri[0], tri[2] - tri[0])
            n1 = np.cross(new[1] - new[0], new[2] - new[0])
            l0, l1 = np.linalg.norm(n0), np.linalg.norm(n1)
            if l0 < 1e-14:
                continue                      # degenerate before: no orientation to keep
            if l1 < 1e-14 or np.dot(n0, n1) / (l0 * l1) < cos_min:
                return False
        return True

    def target(self, a: int, b: int, option: int) -> np.ndarray:
        if option == 0:
            return self.V[a].copy()
        if option == 1:
            return self.V[b].copy()
        return 0.5 * (self.V[a] + self.V[b])

    # ------------------------------------------------------------- collapse
    def collapse(self, a: int, b: int, p: np.ndarray) -> int:
        """Merges b into a at position p. Returns the number of removed faces."""
        shared = self.inc[a] & self.inc[b]
        removed = 0
        for f in shared:
            self.alive[f] = False
            removed += 1
            for v in self.F[f]:
                self.inc[v].discard(f)
        for f in list(self.inc[b]):
            self.F[f][self.F[f] == b] = a
            self.inc[a].add(f)
        self.inc[b] = set()
        self.V[a] = p
        # duplicates (possible on non-manifold input): keep the first copy
        seen = {}
        for f in sorted(self.inc[a]):
            key = tuple(sorted(self.F[f].tolist()))
            if len(set(key)) < 3 or key in seen:
                self.alive[f] = False
                removed += 1
                for v in self.F[f]:
                    self.inc[v].discard(f)
            else:
                seen[key] = f
        return removed


def apply_round(cm: CollapseMesh, edges: np.ndarray, costs: np.ndarray, valid: np.ndarray | None,
                max_remove: int, max_frac: float = 0.2, max_turn_deg: float = 75.0,
                return_used: bool = False):
    """Greedy round: cheapest (edge, option) pairs with disjoint 1-rings.

    edges (E, 2), costs (E, 3), valid (E, 3) or None (then validity is checked
    lazily). Candidates are visited in increasing cost; an edge whose cheapest
    option is invalid may still be collapsed with its next option. Stops after
    removing `max_remove` faces or collapsing `max_frac` of the edges. Returns the
    number of removed faces (and the indices of the collapsed edges).
    """
    c = costs if valid is None else np.where(valid, costs, np.inf)
    flat = c.ravel()
    order = np.argsort(flat, kind="stable")
    locked = np.zeros(len(cm.V), bool)
    used = np.zeros(len(edges), bool)
    removed, done, limit = 0, 0, max(1, int(max_frac * len(edges)))
    collapsed = []
    for k in order:
        if not np.isfinite(flat[k]) or removed >= max_remove or done >= limit:
            break
        i, opt = divmod(int(k), 3)
        if used[i]:
            continue
        a, b = edges[i]
        if locked[a] or locked[b]:
            continue
        p = cm.target(a, b, opt)
        if not cm.can_collapse(a, b, p, max_turn_deg):
            continue
        used[i] = True
        ring = cm.neighbors(a) | cm.neighbors(b) | {a, b}
        keep, gone = (b, a) if opt == 1 else (a, b)
        removed += cm.collapse(keep, gone, p)
        locked[list(ring)] = True
        done += 1
        collapsed.append(i)
    return (removed, collapsed) if return_used else removed
