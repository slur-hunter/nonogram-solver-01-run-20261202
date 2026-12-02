// Nonogram solver entry for nonogram-solver-01-run-20261202.
// One run answers all 10 instances: reads /input/<id>/puzzle.txt, writes
// /output/<id>/solution.txt ('#' filled, '.' empty, one line per row).
//
// Method (all my own code, standard techniques):
//   1. Exact line solving: each row/column solved by a forward/backward DP over
//      its clue, intersected over all feasible placements, iterated to a fixed
//      point (dirty-line propagation).
//   2. Probing at the root: each unknown cell tried both ways; a value that
//      contradicts is ruled out; cells both trials agree on are fixed.
//   3. Depth-first search over the remaining unknowns, branching on the first
//      unknown cell of the line with the fewest unknowns, with propagation at
//      every node. Value order comes from a guide grid when one is available.
//   4. Guide grid: a coordinate-descent local search (re-place one line at a
//      time with the DP-best placement for the perpendicular lines' energy,
//      with deterministic kicks) that runs only when the plain search fails.
// Determinism: every budget is a count of work units (line solves, search
// nodes, sweeps), never the wall clock. The only randomness is a PRNG seeded
// from the puzzle text itself, so two executions write identical bytes.
// No clock, environment, or outside file is read as a source of variation.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;
const INF = 1e9;

function hashText(s: string): number {
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

type Puzzle = { width: number; height: number; rows: number[][]; cols: number[][] };

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number);
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    width: width!,
    height: height!,
    rows: lines.slice(1, 1 + height!).map(clue),
    cols: lines.slice(1 + height!, 1 + height! + width!).map(clue),
  };
}

/** Block lengths of a 0/1 line. */
function lineRuns(cells: Int8Array | Uint8Array, clue: number[]): number {
  let d = 0;
  let run = 0;
  let bi = 0;
  const n = cells.length;
  for (let i = 0; i <= n; i++) {
    const filled = i < n && cells[i] === 1;
    if (filled) run++;
    else if (run > 0) {
      d += Math.abs(run - (bi < clue.length ? clue[bi]! : 0));
      bi++;
      run = 0;
    }
  }
  for (; bi < clue.length; bi++) d += clue[bi]!;
  return d;
}

/**
 * One line solved exactly: `line` (UNKNOWN/FILLED/EMPTY) against `clue`.
 * Writes the cells every feasible placement agrees on into `out`.
 * Returns false when no placement fits (contradiction).
 * `sc` is reusable scratch space sized for the longest line / most blocks.
 */
type Scratch = {
  emptyBefore: Int32Array;
  filledBefore: Int32Array;
  fwd: Uint8Array;
  bwd: Uint8Array;
  canEmpty: Uint8Array;
  fillMark: Int32Array;
};

function makeScratch(maxLen: number, maxBlocks: number): Scratch {
  return {
    emptyBefore: new Int32Array(maxLen + 1),
    filledBefore: new Int32Array(maxLen + 1),
    fwd: new Uint8Array((maxBlocks + 1) * (maxLen + 1)),
    bwd: new Uint8Array((maxBlocks + 1) * (maxLen + 2)),
    canEmpty: new Uint8Array(maxLen),
    fillMark: new Int32Array(maxLen + 1),
  };
}

function solveLine(line: Int8Array, clue: number[], out: Int8Array, sc: Scratch): boolean {
  const L = line.length;
  const k = clue.length;
  const { emptyBefore, filledBefore, fwd, bwd, canEmpty, fillMark } = sc;
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i]! + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i]! + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a: number, b: number): boolean => emptyBefore[b]! - emptyBefore[a]! === 0;
  const noFilled = (a: number, b: number): boolean => filledBefore[b]! - filledBefore[a]! === 0;
  const W1 = L + 1;
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  // Boundary: j >= 1 blocks cannot fit in zero cells. The DP loops below
  // never write fwd[j][0], so with a reused scratch buffer it would hold a
  // stale value from an earlier line — zero it explicitly every call.
  for (let j = 1; j <= k; j++) fwd[j * W1] = 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  const W2 = L + 2;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  // Boundary: blocks j..k-1 (j < k) cannot fit in zero remaining cells.
  // The DP loops below never write bwd[j][L]; zero it explicitly every call
  // so a reused scratch buffer cannot leak a stale value in.
  for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) {
      canEmpty[c] = 0;
      continue;
    }
    let ce = 0;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        ce = 1;
        break;
      }
    }
    canEmpty[c] = ce;
  }
  fillMark.fill(0);
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right =
        j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]!++;
      fillMark[e]!--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c]!;
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

function verifyGrid(p: Puzzle, grid: Int8Array): boolean {
  const { width: W, height: H } = p;
  const same = (a: number[], b: number[]): boolean => a.length === b.length && a.every((v, i) => v === b[i]);
  const runsOf = (cells: number[]): number[] => {
    const out: number[] = [];
    let run = 0;
    for (const c of cells) {
      if (c === FILLED) run++;
      else if (run > 0) {
        out.push(run);
        run = 0;
      }
    }
    if (run > 0) out.push(run);
    return out;
  };
  for (let y = 0; y < H; y++) {
    const row: number[] = [];
    for (let x = 0; x < W; x++) row.push(grid[y * W + x]!);
    if (!same(runsOf(row), p.rows[y]!)) return false;
  }
  for (let x = 0; x < W; x++) {
    const col: number[] = [];
    for (let y = 0; y < H; y++) col.push(grid[y * W + x]!);
    if (!same(runsOf(col), p.cols[x]!)) return false;
  }
  return true;
}

class Solver {
  p: Puzzle;
  sc: Scratch;
  work = 0;
  rowBuf: Int8Array;
  rowOut: Int8Array;
  colBuf: Int8Array;
  colOut: Int8Array;

  constructor(p: Puzzle) {
    this.p = p;
    const maxLen = Math.max(p.width, p.height);
    const maxBlocks = Math.max(...p.rows.map((r) => r.length), ...p.cols.map((c) => c.length));
    this.sc = makeScratch(maxLen, maxBlocks);
    this.rowBuf = new Int8Array(p.width);
    this.rowOut = new Int8Array(p.width);
    this.colBuf = new Int8Array(p.height);
    this.colOut = new Int8Array(p.height);
  }

  /** Line solving to a fixed point. Returns 'solved' | 'stuck' | 'contradiction'. */
  propagate(
    grid: Int8Array,
    budget: number,
    dirtyRows: Uint8Array | null = null,
    dirtyCols: Uint8Array | null = null,
    changed: number[] | null = null,
  ): string {
    const { width: W, height: H, rows, cols } = this.p;
    const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
    const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
    for (let more = true; more; ) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        let unknown = 0;
        for (let x = 0; x < W; x++) {
          this.rowBuf[x] = grid[y * W + x]!;
          if (this.rowBuf[x] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++this.work > budget) return 'stuck';
        if (!solveLine(this.rowBuf, rows[y]!, this.rowOut, this.sc)) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (this.rowOut[x] !== this.rowBuf[x]) {
            grid[y * W + x] = this.rowOut[x]!;
            if (changed) changed.push(y * W + x);
            colDirty[x] = 1;
            more = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!colDirty[x]) continue;
        colDirty[x] = 0;
        let unknown = 0;
        for (let y = 0; y < H; y++) {
          this.colBuf[y] = grid[y * W + x]!;
          if (this.colBuf[y] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++this.work > budget) return 'stuck';
        if (!solveLine(this.colBuf, cols[x]!, this.colOut, this.sc)) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (this.colOut[y] !== this.colBuf[y]) {
            grid[y * W + x] = this.colOut[y]!;
            if (changed) changed.push(y * W + x);
            rowDirty[y] = 1;
            more = true;
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return verifyGrid(this.p, grid) ? 'solved' : 'contradiction';
  }

  /** Probing: try each unknown cell both ways with propagation. Mutates grid. */
  probe(grid: Int8Array, budget: number): string {
    const { width: W, height: H } = this.p;
    const startWork = this.work;
    let status = this.propagate(grid, startWork + budget);
    if (status !== 'stuck') return status;
    for (let moved = true; moved; ) {
      moved = false;
      for (let cell = 0; cell < grid.length; cell++) {
        if (grid[cell] !== UNKNOWN) continue;
        if (this.work - startWork > budget) return 'stuck';
        const y = (cell / W) | 0;
        const x = cell % W;
        // Trial FILLED.
        const gA = grid.slice();
        gA[cell] = FILLED;
        const drA = new Uint8Array(H);
        const dcA = new Uint8Array(W);
        drA[y] = 1;
        dcA[x] = 1;
        const changedA: number[] = [];
        const sA = this.propagate(gA, startWork + budget, drA, dcA, changedA);
        if (sA === 'solved') {
          grid.set(gA);
          return 'solved';
        }
        // Trial EMPTY.
        const gB = grid.slice();
        gB[cell] = EMPTY;
        const drB = new Uint8Array(H);
        const dcB = new Uint8Array(W);
        drB[y] = 1;
        dcB[x] = 1;
        const changedB: number[] = [];
        const sB = this.propagate(gB, startWork + budget, drB, dcB, changedB);
        if (this.work - startWork > budget) return 'stuck';
        if (sB === 'solved' && sA === 'contradiction') {
          grid.set(gB);
          return 'solved';
        }
        if (sA === 'contradiction' && sB === 'contradiction') return 'contradiction';
        let changed = false;
        if (sA === 'contradiction') {
          grid.set(gB);
          changed = true;
        } else if (sB === 'contradiction') {
          grid.set(gA);
          changed = true;
        } else {
          // Cells both trials agree on are forced, even when neither trial
          // contradicts. This is the bulk of probing's power: without it the
          // root probe leaves ~1800 unknowns on the medium puzzles instead
          // of ~26. The scan is over the trial grids' changed cells only
          // (see changedA/changedB), not the whole grid.
          for (const i of changedA) {
            if (grid[i] === UNKNOWN && gA[i] !== UNKNOWN && gA[i] === gB[i]) {
              grid[i] = gA[i]!;
              changed = true;
            }
          }
          for (const i of changedB) {
            if (grid[i] === UNKNOWN && gA[i] !== UNKNOWN && gA[i] === gB[i]) {
              grid[i] = gA[i]!;
              changed = true;
            }
          }
          if (changed) {
            const r = this.propagate(grid, startWork + budget);
            if (r !== 'stuck') return r;
          }
        }
        if (changed) moved = true;
      }
    }
    return 'stuck';
  }

  /** First unknown cell of the line (row or column) with the fewest unknowns. */
  branchCell(grid: Int8Array): number {
    const { width: W, height: H } = this.p;
    let best = -1;
    let bestCount = Infinity;
    for (let y = 0; y < H; y++) {
      let n = 0;
      let first = -1;
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === UNKNOWN) {
          n++;
          if (first < 0) first = y * W + x;
        }
      }
      if (n > 0 && n < bestCount) {
        bestCount = n;
        best = first;
      }
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      let first = -1;
      for (let y = 0; y < H; y++) {
        if (grid[y * W + x] === UNKNOWN) {
          n++;
          if (first < 0) first = y * W + x;
        }
      }
      if (n > 0 && n < bestCount) {
        bestCount = n;
        best = first;
      }
    }
    return best;
  }

  /**
   * Depth-first search. `guide` (0/1 grid, optional) orders values: the guide's
   * value is tried first. Returns a solved grid or null. Budget counts nodes.
   */
  dfs(
    start: Int8Array,
    nodeBudget: number,
    guide: Int8Array | null,
    workBudget = Infinity,
  ): Int8Array | null {
    const { width: W, height: H } = this.p;
    const workStart = this.work;
    let nodes = 0;
    const overWork = (): boolean => this.work - workStart > workBudget;
    // Propagation is incremental: only the branched cell's row and column
    // start dirty (the root starts with everything dirty). This is what
    // keeps a node cheap: a branch changes one cell, so only its two lines
    // are re-solved first and the cascade follows only real changes.
    const visit = (grid: Int8Array, dRow: number, dCol: number): Int8Array | null => {
      if (++nodes > nodeBudget || overWork()) return null;
      let dr: Uint8Array | null = null;
      let dc: Uint8Array | null = null;
      if (dRow >= 0) {
        dr = new Uint8Array(H);
        dc = new Uint8Array(W);
        dr[dRow] = 1;
        dc[dCol] = 1;
      }
      let status = this.propagate(grid, Infinity, dr, dc);
      if (status === 'contradiction') return null;
      if (status === 'solved') return grid;
      if (nodes > nodeBudget || overWork()) return null;
      // Probing at the node: trying each unknown cell both ways prunes the
      // tree far more than the extra work costs (this is what makes the
      // medium puzzles fall). Work-capped per node so a wide node cannot
      // eat the whole budget.
      status = this.probe(grid, 6000);
      if (status === 'contradiction') return null;
      if (status === 'solved') return grid;
      if (nodes > nodeBudget || overWork()) return null;
      const cell = this.branchCell(grid);
      if (cell < 0) return null;
      const first = guide ? (guide[cell] === 1 ? FILLED : EMPTY) : FILLED;
      const second = first === FILLED ? EMPTY : FILLED;
      const cy = (cell / W) | 0;
      const cx = cell % W;
      for (const v of [first, second]) {
        const g = grid.slice();
        g[cell] = v;
        const r = visit(g, cy, cx);
        if (r) return r;
        if (nodes > nodeBudget || overWork()) return null;
      }
      return null;
    };
    return visit(start.slice(), -1, -1);
  }
}

/** DP: best placement of a clue in a line minimising the sum of cell costs. */
function bestPlacement(clue: number[], costF: Float64Array, costE: Float64Array): Uint8Array | null {
  const L = costF.length;
  const k = clue.length;
  const dp = new Float64Array((k + 1) * (L + 1)).fill(Infinity);
  const ch = new Int8Array((k + 1) * (L + 1));
  const W = L + 1;
  dp[0] = 0;
  for (let i = 1; i <= L; i++) dp[i] = dp[i - 1]! + costE[i - 1]!;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    for (let i = 1; i <= L; i++) {
      let best = dp[j * W + i - 1]! + costE[i - 1]!;
      let c = 0;
      if (i >= len) {
        let s = 0;
        for (let t = i - len; t < i; t++) s += costF[t]!;
        let prev: number;
        if (j === 1) prev = dp[i - len]!;
        else prev = i - len >= 1 ? dp[(j - 1) * W + i - len - 1]! + costE[i - len - 1]! : Infinity;
        const cand = prev + s;
        if (cand < best) {
          best = cand;
          c = 1;
        }
      }
      dp[j * W + i] = best;
      ch[j * W + i] = c;
    }
  }
  if (!isFinite(dp[k * W + L]!) || dp[k * W + L]! >= INF) return null;
  const out = new Uint8Array(L);
  let j = k;
  let i = L;
  while (j > 0) {
    if (ch[j * W + i] === 1) {
      const len = clue[j - 1]!;
      for (let t = i - len; t < i; t++) out[t] = 1;
      i = j === 1 ? i - len : i - len - 1;
      j--;
    } else i--;
  }
  return out;
}

/**
 * Coordinate-descent local search producing a guide grid (0/1). Re-places one
 * line at a time with the DP-best placement for the perpendicular lines'
 * block-distance energy, with deterministic kicks on stagnation.
 * Bounded by `maxSweeps` (a work count, not a clock).
 */
function localSearch(p: Puzzle, seed: number, maxSweeps: number): { grid: Int8Array; energy: number } {
  const { width: W, height: H } = p;
  const rnd = mulberry32(seed);
  const g = new Int8Array(W * H);
  const costF = new Float64Array(Math.max(W, H));
  const costE = new Float64Array(Math.max(W, H));
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      costF[x] = rnd();
      costE[x] = rnd();
    }
    const pl = bestPlacement(p.rows[y]!, costF.subarray(0, W), costE.subarray(0, W));
    for (let x = 0; x < W; x++) g[y * W + x] = pl ? pl[x]! : 0;
  }
  const rowE = new Int32Array(H);
  const colE = new Int32Array(W);
  const colBuf = new Int8Array(H);
  const getCol = (x: number): Int8Array => {
    for (let y = 0; y < H; y++) colBuf[y] = g[y * W + x]!;
    return colBuf;
  };
  let total = 0;
  for (let y = 0; y < H; y++) {
    rowE[y] = lineRuns(g.subarray(y * W, (y + 1) * W), p.rows[y]!);
    total += rowE[y]!;
  }
  for (let x = 0; x < W; x++) {
    colE[x] = lineRuns(getCol(x), p.cols[x]!);
    total += colE[x]!;
  }
  let bestE = total;
  let sinceBest = 0;
  const rowBestResponse = (y: number, temp: number): void => {
    for (let x = 0; x < W; x++) {
      const cur = g[y * W + x]!;
      const col = getCol(x);
      col[y] = 1;
      const eF = lineRuns(col, p.cols[x]!);
      col[y] = 0;
      const eE = lineRuns(col, p.cols[x]!);
      col[y] = cur;
      costF[x] = eF;
      costE[x] = eE;
    }
    const place = bestPlacement(p.rows[y]!, costF.subarray(0, W), costE.subarray(0, W));
    if (!place) return;
    const oldRow = g.slice(y * W, (y + 1) * W);
    let changed = false;
    for (let x = 0; x < W; x++) {
      if (place[x] !== g[y * W + x]) {
        g[y * W + x] = place[x]!;
        changed = true;
      }
    }
    if (!changed) return;
    let newTotal = total - rowE[y]!;
    rowE[y] = 0;
    for (let x = 0; x < W; x++) {
      if (place[x] !== oldRow[x]) {
        newTotal -= colE[x]!;
        colE[x] = lineRuns(getCol(x), p.cols[x]!);
        newTotal += colE[x]!;
      }
    }
    const delta = newTotal - total;
    if (delta <= 0 || rnd() < Math.exp(-delta / temp)) {
      total = newTotal;
      return;
    }
    for (let x = 0; x < W; x++) g[y * W + x] = oldRow[x]!;
    rowE[y] = lineRuns(g.subarray(y * W, (y + 1) * W), p.rows[y]!);
    for (let x = 0; x < W; x++) if (place[x] !== oldRow[x]) colE[x] = lineRuns(getCol(x), p.cols[x]!);
  };
  const colBestResponse = (x: number, temp: number): void => {
    for (let y = 0; y < H; y++) {
      const cur = g[y * W + x]!;
      const row = g.subarray(y * W, (y + 1) * W);
      row[x] = 1;
      const eF = lineRuns(row, p.rows[y]!);
      row[x] = 0;
      const eE = lineRuns(row, p.rows[y]!);
      row[x] = cur;
      costF[y] = eF;
      costE[y] = eE;
    }
    const place = bestPlacement(p.cols[x]!, costF.subarray(0, H), costE.subarray(0, H));
    if (!place) return;
    const oldCol = new Int8Array(H);
    for (let y = 0; y < H; y++) oldCol[y] = g[y * W + x]!;
    let changed = false;
    for (let y = 0; y < H; y++) {
      if (place[y] !== g[y * W + x]) {
        g[y * W + x] = place[y]!;
        changed = true;
      }
    }
    if (!changed) return;
    let newTotal = total - colE[x]!;
    colE[x] = 0;
    for (let y = 0; y < H; y++) {
      if (place[y] !== oldCol[y]) {
        newTotal -= rowE[y]!;
        rowE[y] = lineRuns(g.subarray(y * W, (y + 1) * W), p.rows[y]!);
        newTotal += rowE[y]!;
      }
    }
    const delta = newTotal - total;
    if (delta <= 0 || rnd() < Math.exp(-delta / temp)) {
      total = newTotal;
      return;
    }
    for (let y = 0; y < H; y++) g[y * W + x] = oldCol[y]!;
    colE[x] = lineRuns(getCol(x), p.cols[x]!);
    for (let y = 0; y < H; y++) if (place[y] !== oldCol[y]) rowE[y] = lineRuns(g.subarray(y * W, (y + 1) * W), p.rows[y]!);
  };
  const kick = (n: number): void => {
    for (let k = 0; k < n; k++) {
      if (rnd() < 0.5) {
        const y = (rnd() * H) | 0;
        for (let x = 0; x < W; x++) {
          costF[x] = rnd();
          costE[x] = rnd();
        }
        const pl = bestPlacement(p.rows[y]!, costF.subarray(0, W), costE.subarray(0, W));
        if (pl) for (let x = 0; x < W; x++) g[y * W + x] = pl[x]!;
      } else {
        const x = (rnd() * W) | 0;
        for (let y = 0; y < H; y++) {
          costF[y] = rnd();
          costE[y] = rnd();
        }
        const pl = bestPlacement(p.cols[x]!, costF.subarray(0, H), costE.subarray(0, H));
        if (pl) for (let y = 0; y < H; y++) g[y * W + x] = pl[y]!;
      }
    }
    total = 0;
    for (let y = 0; y < H; y++) {
      rowE[y] = lineRuns(g.subarray(y * W, (y + 1) * W), p.rows[y]!);
      total += rowE[y]!;
    }
    for (let x = 0; x < W; x++) {
      colE[x] = lineRuns(getCol(x), p.cols[x]!);
      total += colE[x]!;
    }
  };
  for (let sweep = 0; sweep < maxSweeps && total > 0; sweep++) {
    const temp = Math.max(0.5, 8 * (1 - sweep / maxSweeps));
    const rows = [...Array(H).keys()];
    for (let i = rows.length - 1; i > 0; i--) {
      const j = (rnd() * (i + 1)) | 0;
      [rows[i], rows[j]] = [rows[j]!, rows[i]!];
    }
    for (const y of rows) rowBestResponse(y, temp);
    if (total === 0) break;
    const cols = [...Array(W).keys()];
    for (let i = cols.length - 1; i > 0; i--) {
      const j = (rnd() * (i + 1)) | 0;
      [cols[i], cols[j]] = [cols[j]!, cols[i]!];
    }
    for (const x of cols) colBestResponse(x, temp);
    if (total < bestE) {
      bestE = total;
      sinceBest = 0;
    } else sinceBest++;
    if (sinceBest >= 8) {
      kick(3 + ((rnd() * 8) | 0));
      sinceBest = 0;
      if (total < bestE) bestE = total;
    }
  }
  return { grid: g, energy: total };
}

/**
 * DFS budgets by puzzle area (work counts, never the clock). The work budget
 * is the binding one: a node on a wide puzzle can cost thousands of line
 * solves through its probing, so nodes alone cannot bound the wall time.
 * Large puzzles get a deliberately small work budget — the exact search is
 * not the tool that cracks them (the reference search spends 3M line solves
 * on one and still fails) — so the time is saved for the other instances.
 */
function dfsBudget(p: Puzzle): { nodes: number; work: number } {
  const area = p.width * p.height;
  if (area <= 900) return { nodes: 60000, work: 100000 };
  if (area <= 2500) return { nodes: 60000, work: 150000 };
  return { nodes: 20000, work: 30000 };
}

function solvePuzzle(p: Puzzle, text: string): Int8Array {
  const seed = hashText(text);
  const solver = new Solver(p);
  const grid = new Int8Array(p.width * p.height);
  // 1. Line solving to a fixed point.
  let status = solver.propagate(grid, 200000);
  if (status === 'solved') return grid;
  // 2. Probing at the root (work-capped; keeps whatever it deduces). On the
  // wide puzzles probing barely moves (it leaves ~4000 unknowns), so its
  // budget is small there; on small/medium puzzles it nearly solves them.
  const probeBudget = p.width * p.height <= 2500 ? 120000 : 15000;
  status = solver.probe(grid, probeBudget);
  if (status === 'solved') return grid;
  // 3. Depth-first search.
  const budget = dfsBudget(p);
  let found = solver.dfs(grid, budget.nodes, null, budget.work);
  if (found) return found;
  // 4. Guide-ordered search: local search builds a guide grid, then DFS again.
  const area = p.width * p.height;
  if (area > 900) {
    const guide = localSearch(p, seed, 60);
    if (guide.energy === 0) return guide.grid;
    const grid2 = new Int8Array(p.width * p.height);
    const solver2 = new Solver(p);
    solver2.propagate(grid2, 200000);
    solver2.probe(grid2, 20000);
    found = solver2.dfs(grid2, budget.nodes, guide.grid, budget.work);
    if (found) return found;
  }
  // Unsolved: return the propagated partial grid (unknown cells as empty).
  return grid;
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const { width: W, height: H } = p;
  const lines: string[] = [];
  for (let y = 0; y < H; y++) {
    let s = '';
    for (let x = 0; x < W; x++) s += grid[y * W + x] === FILLED ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const text = readFileSync(join(I, id, 'puzzle.txt'), 'utf8');
  const puzzle = parsePuzzle(text);
  const solution = solvePuzzle(puzzle, text);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, solution));
}
