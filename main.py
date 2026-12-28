#!/usr/bin/env python3
# Killer cage solver for make.fun (N=4..6).
"""Killer cage solver (N=4..6).

Cage combinations are precomputed once per (target, cage size): every
distinct-digit subset of 1..N that sums to the target, in every order.
Search keeps one candidate bitmask per cell and repeatedly:

  * filters each cage's surviving combinations against the masks,
  * intersects each cell's mask with the union of its combinations,
  * applies row/column singleton and hidden-single rules,

then branches on the most constrained cell. Combination lists are kept
per search node so a child only refilters what its parent left.
"""
import itertools
import os
import sys

_comb_cache = {}
_bits_cache = {}


def cage_orders(target, size, n):
    """Every ordering of distinct digits 1..N summing to target."""
    key = (target, size, n)
    hit = _comb_cache.get(key)
    if hit is not None:
        return hit
    if size == 1:
        hit = [(target,)] if 1 <= target <= n else []
    else:
        hit = [perm for subset in itertools.combinations(range(1, n + 1), size)
               if sum(subset) == target
               for perm in itertools.permutations(subset)]
    _comb_cache[key] = hit
    return hit


class KillerSolver:
    """Bitmask CSP solver for one killer-cage puzzle."""

    def __init__(self, n, cage_specs):
        self.n = n
        self.all_bits = (1 << n) - 1
        self.cages = []
        for target, cells in cage_specs:
            bkey = (target, len(cells), n)
            bits = _bits_cache.get(bkey)
            if bits is None:
                bits = [tuple(1 << (v - 1) for v in order)
                        for order in cage_orders(target, len(cells), n)]
                _bits_cache[bkey] = bits
            self.cages.append((
                tuple(r * n + c for r, c in cells),
                bits,
                tuple(enumerate(r * n + c for r, c in cells)),
            ))
        self.units = (
            [[r * n + c for c in range(n)] for r in range(n)]
            + [[r * n + c for r in range(n)] for c in range(n)]
        )
        self._bits = [1 << v for v in range(n)]

    # -- propagation ----------------------------------------------------
    # Cage combinations and unit rules are applied alternately until a
    # full round leaves every domain unchanged.
    def _cage_pass(self, domains, survivors, dirty=None, changed=None):
        """Filter cage combinations; tighten masks. True if consistent."""
        _dom = domains
        for ci, (cells, orders, checks) in enumerate(self.cages):
            if dirty and ci in survivors and dirty.isdisjoint(cells):
                continue
            if survivors is not None and ci in survivors:
                orders = survivors[ci]
            if not orders:
                return False
            dom_checks = [(k, _dom[c]) for k, c in checks]
            live = []
            for o in orders:
                ok = True
                for k, dc in dom_checks:
                    if not o[k] & dc:
                        ok = False
                        break
                if ok:
                    live.append(o)
            if survivors is not None:
                survivors[ci] = live
            if not live:
                return False
            if len(live) == 1:
                o0 = live[0]
                for k, cell in enumerate(cells):
                    if _dom[cell] != o0[k]:
                        domains[cell] = o0[k]
                        if changed is not None:
                            changed.add(cell)
                continue
            for k, cell in enumerate(cells):
                possible = 0
                dc = _dom[cell]
                for o in live:
                    possible |= o[k]
                    if possible == dc: break
                if possible != dc:
                    if not possible:
                        return False
                    domains[cell] = possible
                    if changed is not None:
                        changed.add(cell)
        return True

    def _unit_pass(self, domains, changed=None):
        """Singleton stripping and hidden singles on rows/columns."""
        _bits = self._bits; _dom = domains
        for unit in self.units:
            for cell in unit:
                mask = _dom[cell]
                if mask == 0:
                    return False
                if mask & (mask - 1) == 0:
                    for peer in unit:
                        if peer != cell and _dom[peer] & mask:
                            shrunk = _dom[peer] & ~mask
                            if not shrunk:
                                return False
                            _dom[peer] = shrunk
                            if changed is not None:
                                changed.add(peer)
            for bit in _bits:
                cnt = 0
                only = -1
                for cell in unit:
                    if _dom[cell] & bit:
                        cnt += 1
                        only = cell
                        if cnt > 1:
                            break
                if not cnt:
                    return False
                if cnt == 1 and _dom[only] != bit:
                    _dom[only] = bit
                    if changed is not None:
                        changed.add(only)
        return True

    def _stabilize(self, domains, survivors, dirty=None):
        # One cage pass + one unit pass per round; loop only while a
        # round actually tightened some domain. Cage passes only refilter
        # cages touching a cell changed since their last filter.
        while True:
            changed = set()
            if not self._cage_pass(domains, survivors, dirty, changed):
                return False
            if not changed:
                return True
            changed = set()
            if not self._unit_pass(domains, changed):
                return False
            if not changed:
                return True
            dirty = changed

    # -- search ----------------------------------------------------------
    def solve(self):
        domains = [self.all_bits] * (self.n * self.n)
        if not self._stabilize(domains, {}, None):
            return None
        return self._branch(domains, {})

    def _branch(self, domains, survivors):
        target_cell = -1
        fewest = self.n + 1
        for cell, mask in enumerate(domains):
            if mask & (mask - 1):
                if mask.bit_count() < fewest:
                    fewest = mask.bit_count()
                    target_cell = cell
                    if fewest == 2:
                        break
        if target_cell < 0:
            return domains
        remaining = domains[target_cell]
        while remaining:
            bit = 1 << (remaining.bit_length() - 1)
            trial = list(domains)
            trial[target_cell] = bit
            child_survivors = dict(survivors)
            if self._stabilize(trial, child_survivors, {target_cell}):
                solved = self._branch(trial, child_survivors)
                if solved is not None:
                    return solved
            remaining ^= bit
        return None

def render_solution(n, solution):
    if solution is None:
        return ""
    rows = []
    for r in range(n):
        rows.append(" ".join(
            str(solution[r * n + c].bit_length()) for c in range(n)))
    return "\n".join(rows)


def parse_and_solve(data):
    lines = data.splitlines()
    if not lines:
        return ""
    total = int(lines[0].split()[0])
    pos = 1
    rendered = []
    for _ in range(total):
        while pos < len(lines) and not lines[pos].strip():
            pos += 1
        n, cage_count = map(int, lines[pos].split())
        pos += 1
        specs = []
        for _ in range(cage_count):
            fields = lines[pos].split()
            pos += 1
            target = int(fields[0])
            size = int(fields[1])
            cells = [(int(fields[2 + 2 * i]), int(fields[3 + 2 * i]))
                     for i in range(size)]
            specs.append((target, cells))
        rendered.append(render_solution(n, KillerSolver(n, specs).solve()))
    return "\n".join(rendered) + ("\n" if rendered else "")


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    if os.path.isdir(in_dir):
        for name in sorted(os.listdir(in_dir)):
            if not name.endswith(".in"):
                continue
            with open(os.path.join(in_dir, name), "rb") as fh:
                payload = fh.read().decode()
            os.makedirs(out_dir, exist_ok=True)
            with open(os.path.join(out_dir, name[:-3] + ".out"), "w") as fh:
                fh.write(parse_and_solve(payload))
        return
    sys.stdout.write(parse_and_solve(sys.stdin.read()))


if __name__ == "__main__":
    main()
