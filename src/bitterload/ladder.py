"""Exopeptidase pass in closed form: N-terminal ladder trimming of a population of fragments.

Assumed: an exo stage acts on every molecule the endo stages leave, chains that escaped every
endo stage intact included, and on every N-terminus at once with no competition for enzyme.

Each N-terminus of a fragment is a continuous-time Markov chain on its position s in the chain:
an aminopeptidase step s -> s + 1 at rate a[s] releases residue s as a free amino acid, a
dipeptidyl step s -> s + 2 at rate d[s] releases the dipeptide (s, s + 1). Rates are the stage
exposure times the components' relative rates (specificity.ladder_rates), with steps blocked by
the residues the models name (for example no aminopeptidase step across an Xaa-Pro bond). Both
act at once, so an aminopeptidase that stops at Xaa-Pro resumes after the dipeptidyl peptidase
removes Xaa-Pro.

The chain is solved once per distinct start position, ignoring fragment ends, by uniformization:
occupancy pi(s) at exposure 1 and time-integrated occupancy, truncated where the Poisson tail
falls below TOLERANCE (exact to that tolerance; no sampling). A fragment (s0, e) behaves like
the unbounded chain until its N-terminus reaches e - 2, because every step before then looks
only at residues inside the fragment. Hence, with A(r) and D(r) the probabilities that the step
from r was taken, V(x) = pi(x) + A(x) + D(x) the probability that x was reached, and n = e - s0:

  split_dipeptides (an aminopeptidase also splits a dipeptide):
    remainder (s, e), s0 <= s <= e - 2   pi(s)
    single residue e - 1                 V(e - 1)
    free residue r, r <= e - 2           A(r)
    dipeptide (r, r + 2), r <= e - 2     D(r)
  otherwise (dipeptides are left whole):
    remainder (s, e), s0 <= s <= e - 3   pi(s)
    dipeptide (e - 2, e)                 V(e - 2)
    single residue e - 1                 D(e - 3), or 1 when n = 1
    free residue r, r <= e - 3           A(r)
    dipeptide (r, r + 2), r <= e - 3     D(r)

A dipeptidyl step from e - 2 leaves the dipeptide (e - 2, e) unchanged and is no cut; every other
step counted above is one cut (one free amino group, one water).

With split_dipeptides the fragment allows only the aminopeptidase step from e - 2, while the
unbounded chain also races the dipeptidyl step there, so the table above holds only where a and d
are never both nonzero at one position (engine.py raises otherwise).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

TOLERANCE = 1e-15


@dataclass(frozen=True)
class Occupancy:
    starts: np.ndarray  # chain positions, one row each
    pi: np.ndarray  # (starts, width): P(N-terminus at start + offset) after the stage
    amino: np.ndarray  # (starts, width): P(aminopeptidase step from start + offset taken)
    dipeptidyl: np.ndarray  # (starts, width): P(dipeptidyl step from start + offset taken)

    @property
    def visited(self) -> np.ndarray:
        return self.pi + self.amino + self.dipeptidyl


def occupancy(amino: np.ndarray, dipeptidyl: np.ndarray, starts: np.ndarray) -> Occupancy:
    """Uniformization of the ladder chain from each start; rates already include the exposure."""
    length = len(amino)
    starts = np.asarray(starts, dtype=np.int64)
    exit_rate = amino + dipeptidyl
    lam = float(exit_rate.max()) if length else 0.0
    if lam <= 0.0:
        pi = np.zeros((len(starts), 1))
        pi[:, 0] = 1.0
        zero = np.zeros_like(pi)
        return Occupancy(starts, pi, zero, zero.copy())
    steps = int(stats.poisson.isf(TOLERANCE, lam)) + 2
    width = min(2 * steps + 1, length + 1)
    index = starts[:, None] + np.arange(width)[None, :]
    inside = index < length
    clipped = np.where(inside, index, 0)
    rate_a = np.where(inside, amino[clipped], 0.0)
    rate_d = np.where(inside, dipeptidyl[clipped], 0.0)
    move_a, move_d = rate_a / lam, rate_d / lam
    stay = 1.0 - move_a - move_d
    ks = np.arange(steps + 1)
    pmf = stats.poisson.pmf(ks, lam)
    tail = stats.poisson.sf(ks, lam)  # P(N >= k + 1)
    v = np.zeros((len(starts), width))
    v[:, 0] = 1.0
    pi = np.zeros_like(v)
    integral = np.zeros_like(v)
    for k in ks:
        pi += pmf[k] * v
        integral += tail[k] * v
        nxt = v * stay
        nxt[:, 1:] += v[:, :-1] * move_a[:, :-1]
        nxt[:, 2:] += v[:, :-2] * move_d[:, :-2]
        v = nxt
    integral /= lam
    return Occupancy(starts, pi, integral * rate_a, integral * rate_d)


def limit(amino: np.ndarray, dipeptidyl: np.ndarray, starts: np.ndarray) -> Occupancy:
    """The same quantities at infinite exposure: every ladder runs until it is blocked."""
    length = len(amino)
    starts = np.asarray(starts, dtype=np.int64)
    width = length + 1
    pi = np.zeros((len(starts), width))
    taken_a = np.zeros_like(pi)
    taken_d = np.zeros_like(pi)
    for row, start in enumerate(starts):
        reach = np.zeros(width)
        reach[0] = 1.0
        for offset in range(length - start):
            s = start + offset
            total = amino[s] + dipeptidyl[s]
            if reach[offset] == 0.0:
                continue
            if total <= 0.0:
                pi[row, offset] = reach[offset]
                continue
            taken_a[row, offset] = reach[offset] * amino[s] / total
            taken_d[row, offset] = reach[offset] * dipeptidyl[s] / total
            reach[offset + 1] += taken_a[row, offset]
            if offset + 2 < width:
                reach[offset + 2] += taken_d[row, offset]
    return Occupancy(starts, pi, taken_a, taken_d)


def _lookup(table: np.ndarray, rows: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """table[rows, offsets], zero where the offset is negative or beyond the table."""
    ok = (offsets >= 0) & (offsets < table.shape[1])
    out = np.zeros(len(rows))
    out[ok] = table[rows[ok], offsets[ok]]
    return out


def _prefix(table: np.ndarray, rows: np.ndarray, last: np.ndarray) -> np.ndarray:
    """Sum of table[row, 0..last] per row (0 when last < 0), capped at the table width."""
    cumulative = np.cumsum(table, axis=1)
    capped = np.minimum(last, table.shape[1] - 1)
    out = np.zeros(len(rows))
    ok = capped >= 0
    out[ok] = cumulative[rows[ok], capped[ok]]
    return out


def cuts(occ: Occupancy, starts: np.ndarray, ends: np.ndarray, split: bool) -> np.ndarray:
    """Expected exo cuts per copy of each fragment (start, end)."""
    rows = np.searchsorted(occ.starts, starts)
    n = ends - starts
    last_a = n - (2 if split else 3)
    return _prefix(occ.amino, rows, last_a) + _prefix(occ.dipeptidyl, rows, n - 3)


def products(
    occ: Occupancy, starts: np.ndarray, ends: np.ndarray, copies: np.ndarray, split: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Expected copies of every product span of the fragments; spans may repeat."""
    rows = np.searchsorted(occ.starts, starts)
    n = ends - starts
    width = occ.pi.shape[1]
    out_start, out_end, out_copies = [], [], []

    def emit(start: np.ndarray, end: np.ndarray, value: np.ndarray) -> None:
        keep = value > 0.0
        out_start.append(start[keep])
        out_end.append(end[keep])
        out_copies.append(value[keep])

    # Per-offset terms: remainders, free residues and dipeptides released along the ladder.
    last = n - (2 if split else 3)  # last offset whose own step happens inside the fragment
    span = np.minimum(last, width - 1)
    for offset in range(int(span.max(initial=-1)) + 1):
        live = span >= offset
        if not live.any():
            break
        r, s0, e, y = rows[live], starts[live], ends[live], copies[live]
        pos = s0 + offset
        emit(pos, e, y * occ.pi[r, offset])
        emit(pos, pos + 1, y * occ.amino[r, offset])
        emit(pos, pos + 2, y * occ.dipeptidyl[r, offset])
    one = np.ones(len(rows), dtype=bool)
    if split:
        emit(ends - 1, ends, copies * _lookup(occ.visited, rows, n - 1))
    else:
        dipeptide = n >= 2
        emit(
            (ends - 2)[dipeptide],
            ends[dipeptide],
            copies[dipeptide] * _lookup(occ.visited, rows[dipeptide], (n - 2)[dipeptide]),
        )
        single = copies * _lookup(occ.dipeptidyl, rows, n - 3)
        single = np.where(n == 1, copies, single)
        emit(ends - 1, ends, single * one)
    return (
        np.concatenate(out_start) if out_start else np.zeros(0, dtype=np.int64),
        np.concatenate(out_end) if out_end else np.zeros(0, dtype=np.int64),
        np.concatenate(out_copies) if out_copies else np.zeros(0),
    )


def sample(
    amino: np.ndarray,
    dipeptidyl: np.ndarray,
    start: int,
    end: int,
    split: bool,
    rng: np.random.Generator,
) -> tuple[list[tuple[int, int]], int]:
    """One fragment trimmed by direct simulation (Gillespie) with the fragment's own limits.

    Used to check the closed form; rates include the exposure, run for unit time.
    """
    pieces: list[tuple[int, int]] = []
    cut = 0
    s, clock = start, 0.0
    while True:
        n = end - s
        rate_a = amino[s] if n >= (2 if split else 3) else 0.0
        rate_d = dipeptidyl[s] if n >= 3 else 0.0
        total = rate_a + rate_d
        if total <= 0.0:
            break
        clock += rng.exponential(1.0 / total)
        if clock > 1.0:
            break
        if rng.random() * total < rate_a:
            pieces.append((s, s + 1))
            s += 1
        else:
            pieces.append((s, s + 2))
            s += 2
        cut += 1
    if s < end:
        pieces.append((s, end))
    return pieces, cut
