// Nonogram solver for make.fun nonogram-solver-01-run-20261202.
// One program answers all 10 instances in one run, deterministically, within
// a work budget (line solves counted, never the wall clock).
//
// Method: exact line solving by forward/backward DP to a fixed point, then
// depth-first search branching on whole line placements: at each stuck node
// pick the row or column with the fewest consistent placements (>1) and try
// them in order. A single-cell branch is the fallback when no line has a
// countable placement set. Unsolved-on-budget puzzles are answered with their
// partial grid (unknowns as empty), so every instance is always answered in
// the stated format.
//
// Input:  /input/<id>/puzzle.txt  ("W H", then H row clues, then W column clues)
// Output: /output/<id>/solution.txt ('#' filled, '.' empty, one line per row)
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

type Puzzle = { width: number; height: number; rows: number[][]; cols: number[][] };

// Scratch buffers reused across calls (single-threaded, sequential calls
// only, so reuse is safe). This is the hot path: allocating per line solve
// dominated runtime.
const MAXL = 256;
const MAXK = 128;
const _emptyBefore = new Int32Array(MAXL + 1);
const _filledBefore = new Int32Array(MAXL + 1);
const _fwd = new Uint8Array((MAXK + 1) * (MAXL + 1));
const _bwd = new Uint8Array((MAXK + 1) * (MAXL + 2));
const _canEmpty = new Uint8Array(MAXL);
const _fillMark = new Int32Array(MAXL + 1);
const _rowBuf = new Int8Array(MAXL);
const _rowOut = new Int8Array(MAXL);
const _colBuf = new Int8Array(MAXL);
const _colOut = new Int8Array(MAXL);

// ---------------------------------------------------------------- line DP
// solveLine: every arrangement of `clue` consistent with `line` weighed.
// Writes into `out` the cells all arrangements agree on (FILLED / EMPTY /
// UNKNOWN) and returns false when no arrangement fits.
function solveLine(line: Int8Array, clue: number[], out: Int8Array, L: number): boolean {
  const k = clue.length;
  const emptyBefore = _emptyBefore;
  const filledBefore = _filledBefore;
  emptyBefore[0] = 0;
  filledBefore[0] = 0;
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a: number, b: number): boolean => emptyBefore[b]! - emptyBefore[a]! === 0;
  const noFilled = (a: number, b: number): boolean => filledBefore[b]! - filledBefore[a]! === 0;

  const W1 = L + 1;
  const fwd = _fwd;
  fwd.fill(0, 0, (k + 1) * W1);
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[j * W1 + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && fwd[(j - 1) * W1 + s - 1] === 1;
      }
      fwd[j * W1 + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;

  const W2 = L + 2;
  const bwd = _bwd;
  bwd.fill(0, 0, (k + 1) * W2);
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[j * W2 + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      }
      bwd[j * W2 + i] = ok ? 1 : 0;
    }
  }

  const canEmpty = _canEmpty;
  for (let c = 0; c < L; c++) {
    canEmpty[c] = 0;
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) { canEmpty[c] = 1; break; }
    }
  }
  const fillMark = _fillMark;
  for (let c = 0; c <= L; c++) fillMark[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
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

function propagate(p: Puzzle, grid: Int8Array, work: { n: number }): string {
  const W = p.width;
  const H = p.height;
  const rowDirty = new Uint8Array(H).fill(1);
  const colDirty = new Uint8Array(W).fill(1);
  const rowBuf = _rowBuf;
  const rowOut = _rowOut;
  const colBuf = _colBuf;
  const colOut = _colOut;
  for (let more = true; more;) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unk = 0;
      for (let x = 0; x < W; x++) { rowBuf[x] = grid[y * W + x]!; if (rowBuf[x] === UNKNOWN) unk++; }
      if (unk === 0) continue;
      work.n++;
      if (!solveLine(rowBuf, p.rows[y]!, rowOut, W)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) { grid[y * W + x] = rowOut[x]!; colDirty[x] = 1; more = true; }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unk = 0;
      for (let y = 0; y < H; y++) { colBuf[y] = grid[y * W + x]!; if (colBuf[y] === UNKNOWN) unk++; }
      if (unk === 0) continue;
      work.n++;
      if (!solveLine(colBuf, p.cols[x]!, colOut, H)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) { grid[y * W + x] = colOut[y]!; rowDirty[y] = 1; more = true; }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verify(p, grid) ? 'solved' : 'contradiction';
}

function verify(p: Puzzle, grid: Int8Array): boolean {
  const clueOf = (cells: ArrayLike<number>): number[] => {
    const out: number[] = [];
    let run = 0;
    for (let i = 0; i < cells.length; i++) {
      if (cells[i] === FILLED) run++;
      else if (run > 0) { out.push(run); run = 0; }
    }
    if (run > 0) out.push(run);
    return out;
  };
  const same = (a: number[], b: number[]): boolean => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < p.height; y++) {
    if (!same(clueOf(grid.subarray(y * p.width, (y + 1) * p.width)), p.rows[y]!)) return false;
  }
  for (let x = 0; x < p.width; x++) {
    const col: number[] = [];
    for (let y = 0; y < p.height; y++) col.push(grid[y * p.width + x]!);
    if (!same(clueOf(col), p.cols[x]!)) return false;
  }
  return true;
}

// ------------------------------------------------------- placement counting
// Enumerate placements of `clue` on `line` consistent with known cells.
// Stops as soon as `cap` placements are found; returns the placements found
// (each a Uint8Array mask of filled cells) and whether the count was capped.
function placements(line: Int8Array, clue: number[], cap: number): { list: Uint8Array[]; capped: boolean } {
  const L = line.length;
  const list: Uint8Array[] = [];
  let capped = false;
  const cur = new Uint8Array(L);
  const rec = (j: number, pos: number): void => {
    if (capped) return;
    if (j === clue.length) {
      // No filled cell may remain after the last block.
      for (let i = pos; i < L; i++) if (line[i] === FILLED) return;
      list.push(cur.slice());
      if (list.length >= cap) capped = true;
      return;
    }
    const len = clue[j]!;
    // Minimum space the remaining blocks need after this one.
    let rest = 0;
    for (let t = j + 1; t < clue.length; t++) rest += clue[t]! + 1;
    for (let s = pos; s + len + rest <= L; s++) {
      // Cells before s (from pos) must not be filled.
      let ok = true;
      for (let i = pos; i < s; i++) if (line[i] === FILLED) { ok = false; break; }
      if (!ok) break; // a filled cell here blocks every later start too
      // Block cells must not be empty; cell after block (if any, and not last) must not be filled.
      for (let i = s; i < s + len; i++) if (line[i] === EMPTY) { ok = false; break; }
      if (!ok) continue;
      if (j + 1 < clue.length && s + len < L && line[s + len] === FILLED) continue;
      for (let i = s; i < s + len; i++) cur[i] = 1;
      rec(j + 1, s + len + 1);
      for (let i = s; i < s + len; i++) cur[i] = 0;
      if (capped) return;
    }
  };
  rec(0, 0);
  return { list, capped };
}

function lineCells(p: Puzzle, grid: Int8Array, isRow: boolean, idx: number): Int8Array {
  const n = isRow ? p.width : p.height;
  const out = new Int8Array(n);
  for (let i = 0; i < n; i++) out[i] = grid[isRow ? idx * p.width + i : i * p.width + idx]!;
  return out;
}

function applyPlacement(p: Puzzle, grid: Int8Array, isRow: boolean, idx: number, mask: Uint8Array): void {
  const n = isRow ? p.width : p.height;
  for (let i = 0; i < n; i++) {
    const cell = isRow ? idx * p.width + i : i * p.width + idx;
    if (grid[cell] === UNKNOWN) grid[cell] = mask[i] === 1 ? FILLED : EMPTY;
  }
}

// ------------------------------------------------------------------- search
// DFS with a shared work budget (line solves). Returns the solved grid, or
// null when the budget ran out / the tree was exhausted without a solution.
function search(p: Puzzle, budget: { n: number; limit: number }): Int8Array | null {
  const start = new Int8Array(p.width * p.height);
  const visit = (grid: Int8Array): Int8Array | null => {
    if (budget.n > budget.limit) return null;
    const status = propagate(p, grid, budget);
    if (budget.n > budget.limit) return null;
    if (status === 'contradiction') return null;
    if (status === 'solved') return grid;

    // Choose the branch line: fewest consistent placements (>1), lines with
    // at most 16 unknown cells only (placement counting stays cheap).
    let best: { isRow: boolean; idx: number; list: Uint8Array[] } | null = null;
    let bestCell = -1;
    let bestCellCount = Infinity;
    const consider = (isRow: boolean, idx: number, clue: number[]): void => {
      const line = lineCells(p, grid, isRow, idx);
      let unk = 0;
      let first = -1;
      for (let i = 0; i < line.length; i++) if (line[i] === UNKNOWN) { unk++; if (first < 0) first = i; }
      if (unk === 0) return;
      if (unk < bestCellCount) {
        bestCellCount = unk;
        bestCell = isRow ? idx * p.width + first : first * p.width + idx;
      }
      if (unk > 16) return;
      const { list, capped } = placements(line, clue, 65);
      if (capped || list.length <= 1) return; // 0 = contradiction (propagate missed it), 1 = forced (propagate missed it)
      if (!best || list.length < best.list.length) best = { isRow, idx, list };
    };
    for (let y = 0; y < p.height; y++) consider(true, y, p.rows[y]!);
    for (let x = 0; x < p.width; x++) consider(false, x, p.cols[x]!);

    if (best) {
      for (const mask of best.list) {
        const g = grid.slice();
        applyPlacement(p, g, best.isRow, best.idx, mask);
        const r = visit(g);
        if (r) return r;
        if (budget.n > budget.limit) return null;
      }
      return null;
    }
    // Fallback: single-cell branch on the first unknown of the most
    // constrained line.
    if (bestCell < 0) return null;
    for (const v of [FILLED, EMPTY]) {
      const g = grid.slice();
      g[bestCell] = v;
      const r = visit(g);
      if (r) return r;
      if (budget.n > budget.limit) return null;
    }
    return null;
  };
  return visit(start);
}

// --------------------------------------------------------------------- main
function readPuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number);
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return {
    width: width!,
    height: height!,
    rows: lines.slice(1, 1 + height!).map(clue),
    cols: lines.slice(1 + height!, 1 + height! + width!).map(clue),
  };
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += grid[y * p.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

// Work budget: line solves. Split by puzzle size so one hard puzzle cannot
// starve the rest; the whole set stays far inside the 60 s wall on a slow
// machine (calibrated on the practice set, see TESTS.md).
function budgetFor(cells: number): number {
  if (cells <= 700) return 12000;
  if (cells <= 1500) return 25000;
  if (cells <= 2600) return 60000;
  return 120000;
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const puzzle = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const budget = { n: 0, limit: budgetFor(puzzle.width * puzzle.height) };
  const solved = search(puzzle, budget);
  // Fallback on budget exhaustion: propagate-only partial grid, unknowns empty.
  const grid = solved ?? (() => {
    const g = new Int8Array(puzzle.width * puzzle.height);
    propagate(puzzle, g, { n: 0 });
    return g;
  })();
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}
