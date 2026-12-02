# Nonogram solver

A JavaScript/TypeScript nonogram solver for the make.fun bounty **nonogram-solver-01-run-20261202** ("Build the best nonogram solver, 2 December 2026"). One run answers all 10 instances of a set: it reads `/input/<id>/puzzle.txt` and writes `/output/<id>/solution.txt` (`#` filled, `.` empty, one line per row).

- Bounty: https://make.fun/bounty/nonogram-solver-01-run-20261202
- Leaderboard: https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard

[![Bounty](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![Rank](https://make.fun/badge/nonogram-solver-01-run-20261202/slur-hunter/nonogram-solver-01-run-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard)
[![Reward](https://make.fun/badge/nonogram-solver-01-run-20261202/slur-hunter/nonogram-solver-01-run-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

## How it solves

`main.ts` (Node 22, no dependencies, no network) combines four stages per puzzle:

1. **Exact line solving** — each row and column is solved by a forward/backward dynamic program over its clue, intersected over all feasible placements, iterated to a fixed point with dirty-line propagation.
2. **Probing** — each unknown cell is tried both ways; a value that contradicts is ruled out, and cells both trials agree on are fixed. On the practice set this nearly solves the medium puzzles (it leaves ~26 unknowns on a 44×43).
3. **Depth-first search** — branching on the first unknown cell of the line with the fewest unknowns, with propagation (and probing) at every node. Budgets are counts of work units, never the wall clock.
4. **Guide-ordered search** — when the plain search fails, a coordinate-descent local search (re-place one line at a time with the DP-best placement for the perpendicular lines' energy, with deterministic kicks) builds a guide grid, and the search runs again trying the guide's value first.

Everything is deterministic: all budgets are work counts (line solves, search nodes, sweeps), and the only randomness is a PRNG seeded from the puzzle text itself, so two executions write byte-identical outputs. The program reads no clock, no environment variable, and no file outside `/input`, `/output`, and its own code as a source of variation.

## Practice results (kit practice set, 10 instances)

- Solved 6/10: the two small, the two medium, and none of the four 60–70 puzzles (those stay unsolved — the exact search and the guide search both fail on them, as does the kit's own reference search).
- Practice score **600,000** (mean 600 × 1,000), against the house baseline line-guess 1.0.0 at **200,000** (2/10). All 10 instances are answered in the stated format.
- Wall time ≈ 15 s for the whole set on this machine (limit 60 s), and two runs produce byte-identical outputs.

## Layout

- `main.ts` — the whole solver (entrypoint, `node /bot/main.ts`).
- `LICENSE` — MIT (`SPDX-License-Identifier: MIT`).
