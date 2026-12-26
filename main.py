#!/usr/bin/env python3
# Killer cage solver: cage digit-combination enumeration (distinct digits
# 1..N summing to the target, all permutations) + bitmask candidate
# propagation (cage tuples, row/col singles and hidden singles) + MRV
# branching. stdlib only.
import itertools
import os
import sys

_TUPLE_CACHE = {}


def _cage_tuples(target, m, n):
    """All value tuples (one per cage cell, in listed order) with distinct
    digits 1..N summing to target."""
    key = (target, m, n)
    got = _TUPLE_CACHE.get(key)
    if got is not None:
        return got
    out = []
    if m == 1:
        if 1 <= target <= n:
            out = [(target,)]
    else:
        for combo in itertools.combinations(range(1, n + 1), m):
            if sum(combo) == target:
                out.extend(itertools.permutations(combo))
    _TUPLE_CACHE[key] = out
    return out


class _Solver:
    def __init__(self, n, cages):
        self.n = n
        self.full = (1 << n) - 1
        self.cages = []  # (cell_indices tuple, tuples as list of value-bit tuples)
        for target, cells in cages:
            tuples = _cage_tuples(target, len(cells), n)
            self.cages.append((tuple(r * n + c for r, c in cells),
                               [tuple(1 << (v - 1) for v in t) for t in tuples]))
        self.units = []
        for r in range(n):
            self.units.append([r * n + c for c in range(n)])
        for c in range(n):
            self.units.append([r * n + c for r in range(n)])

    def _propagate(self, masks, cached=None):
        """Mutate masks (list of bit ints) to a fixpoint; return False on
        contradiction, True otherwise. `cached` maps cage index -> tuple
        list already filtered against the current masks (masks only shrink,
        so a cached list stays valid); updated in place."""
        n = self.n
        changed = True
        while changed:
            changed = False
            for ci, (cells, tuples) in enumerate(self.cages):
                if cached is not None and ci in cached:
                    tuples = cached[ci]
                if not tuples:
                    return False
                kept = [t for t in tuples
                        if all(t[k] & masks[cells[k]] for k in range(len(cells)))]
                if cached is not None:
                    cached[ci] = kept
                if not kept:
                    return False
                for k, cell in enumerate(cells):
                    union = 0
                    for t in kept:
                        union |= t[k]
                    if union != masks[cell]:
                        if not union:
                            return False
                        masks[cell] = union
                        changed = True
            for unit in self.units:
                for cell in unit:
                    m = masks[cell]
                    if m == 0:
                        return False
                    if m & (m - 1) == 0:  # singleton: strip from unit peers
                        for peer in unit:
                            if peer != cell and masks[peer] & m:
                                nm = masks[peer] & ~m
                                if not nm:
                                    return False
                                masks[peer] = nm
                                changed = True
                for v in range(n):
                    bit = 1 << v
                    places = [cell for cell in unit if masks[cell] & bit]
                    if not places:
                        return False
                    if len(places) == 1 and masks[places[0]] != bit:
                        masks[places[0]] = bit
                        changed = True
        return True

    def solve(self):
        masks = [self.full] * (self.n * self.n)
        if not self._propagate(masks, {}):
            return None
        return self._search(masks, {})

    def _search(self, masks, cached):
        best_cell = -1
        best_cnt = self.n + 1
        for cell, m in enumerate(masks):
            if m & (m - 1):  # not singleton
                cnt = m.bit_count()
                if cnt < best_cnt:
                    best_cnt = cnt
                    best_cell = cell
                    if cnt == 2:
                        break
        if best_cell < 0:
            return masks
        m = masks[best_cell]
        v = 1
        while m:
            if m & 1:
                trial = list(masks)
                trial[best_cell] = 1 << (v - 1)
                tcached = dict(cached)
                if self._propagate(trial, tcached):
                    r = self._search(trial, tcached)
                    if r is not None:
                        return r
            m >>= 1
            v += 1
        return None


def solve_puzzle(n, cages):
    sol = _Solver(n, cages).solve()
    if sol is None:
        return ""
    return "\n".join(
        " ".join(str(sol[r * n + c].bit_length()) for c in range(n))
        for r in range(n))


def solve_text(data):
    lines = data.splitlines()
    if not lines:
        return ""
    t = int(lines[0].split()[0])
    pos = 1
    out = []
    for _ in range(t):
        while pos < len(lines) and not lines[pos].strip():
            pos += 1
        n, k = map(int, lines[pos].split())
        pos += 1
        cages = []
        for _ in range(k):
            parts = lines[pos].split()
            pos += 1
            target = int(parts[0])
            m = int(parts[1])
            cells = [(int(parts[2 + 2 * i]), int(parts[3 + 2 * i]))
                     for i in range(m)]
            cages.append((target, cells))
        out.append(solve_puzzle(n, cages))
    # Each puzzle's N answer lines are contiguous; the token checker
    # does not require a blank line between puzzles.
    return "\n".join(out) + ("\n" if out else "")


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    if os.path.isdir(in_dir):
        for name in sorted(os.listdir(in_dir)):
            if not name.endswith(".in"):
                continue
            with open(os.path.join(in_dir, name), "rb") as fh:
                data = fh.read().decode()
            os.makedirs(out_dir, exist_ok=True)
            with open(os.path.join(out_dir, name[:-3] + ".out"), "w") as fh:
                fh.write(solve_text(data))
        return
    sys.stdout.write(solve_text(sys.stdin.read()))


if __name__ == "__main__":
    main()
