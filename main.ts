// Nonogram solver: exact line solving + probing + incremental DFS.
// Fast: solveLine reuses scratch buffers (single-threaded, sequential use).
// Search: the root is probed; at every deeper node the grid is probed again
// while few cells are unknown (that is where probing cascades and finishes
// puzzles plain DFS cannot), otherwise it is line-solved only. All budgets
// are counts (line solves), never wall-clock time, so two executions agree.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const U = 0, F = 1, E = 2;

type Puz = { w: number; h: number; rows: number[][]; cols: number[][] };

// Scratch buffers for solveLine, sized for the largest lines in the set.
const MAXL = 128, MAXK = 64;
const emptyBefore = new Int32Array(MAXL + 1);
const filledBefore = new Int32Array(MAXL + 1);
const fwd = new Uint8Array((MAXK + 1) * (MAXL + 1));
const bwd = new Uint8Array((MAXK + 1) * (MAXL + 2));
const canEmpty = new Uint8Array(MAXL);
const fillMark = new Int32Array(MAXL + 1);

// Probe a node only while this many cells are still unknown (or at the root).
const PROBE_MAX_UNKNOWN = 300;

function lineClue(c: ArrayLike<number>): number[] {
  const out: number[] = [];
  let run = 0;
  for (let i = 0; i < c.length; i++) {
    if (c[i] === F) run++;
    else if (run > 0) { out.push(run); run = 0; }
  }
  if (run > 0) out.push(run);
  return out;
}

// Exact line solver: every cell all block arrangements agree on.
// Returns false when no arrangement fits.
function solveLine(line: Int8Array, clue: number[], out: Int8Array): boolean {
  const L = line.length, k = clue.length;
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === E ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === F ? 1 : 0);
  }
  const noEmpty = (a: number, b: number) => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a: number, b: number) => filledBefore[b] - filledBefore[a] === 0;
  const W1 = L + 1;
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) fwd[j * W1] = 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[j * W1 + i - 1] === 1 && line[i - 1] !== F;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== F && fwd[(j - 1) * W1 + s - 1] === 1;
      }
      fwd[j * W1 + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  const W2 = L + 2;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== F && bwd[j * W2 + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== F && bwd[(j + 1) * W2 + e + 1] === 1;
      }
      bwd[j * W2 + i] = ok ? 1 : 0;
    }
  }
  canEmpty.fill(0, 0, L);
  fillMark.fill(0, 0, L + 1);
  for (let c = 0; c < L; c++) {
    if (line[c] === F) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) { canEmpty[c] = 1; break; }
    }
  }
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== F && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== F && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++; fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const f = run > 0, e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? U : f ? F : E;
  }
  return true;
}

function verify(p: Puz, g: Int8Array): boolean {
  const same = (a: number[], b: number[]) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < p.h; y++) if (!same(lineClue(g.subarray(y * p.w, (y + 1) * p.w)), p.rows[y]!)) return false;
  for (let x = 0; x < p.w; x++) {
    const col = new Int8Array(p.h);
    for (let y = 0; y < p.h; y++) col[y] = g[y * p.w + x]!;
    if (!same(lineClue(col), p.cols[x]!)) return false;
  }
  return true;
}

// Line solving to a fixed point. Dirty flags limit re-solving to lines the
// branch cell can affect; null means all lines (root call).
function lineSolve(p: Puz, g: Int8Array, budget: number, dr: Uint8Array | null = null, dc: Uint8Array | null = null): { s: string; w: number } {
  const W = p.w, H = p.h;
  const rowDirty = dr ?? new Uint8Array(H).fill(1);
  const colDirty = dc ?? new Uint8Array(W).fill(1);
  const rowBuf = new Int8Array(W), rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H), colOut = new Int8Array(H);
  let work = 0;
  for (let more = true; more;) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unk = 0;
      for (let x = 0; x < W; x++) { rowBuf[x] = g[y * W + x]!; if (rowBuf[x] === U) unk++; }
      if (unk === 0) continue;
      if (++work > budget) return { s: 'stuck', w: work };
      if (!solveLine(rowBuf, p.rows[y]!, rowOut)) return { s: 'contradiction', w: work };
      for (let x = 0; x < W; x++) if (rowOut[x] !== rowBuf[x]) { g[y * W + x] = rowOut[x]!; colDirty[x] = 1; more = true; }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unk = 0;
      for (let y = 0; y < p.h; y++) { colBuf[y] = g[y * W + x]!; if (colBuf[y] === U) unk++; }
      if (unk === 0) continue;
      if (++work > budget) return { s: 'stuck', w: work };
      if (!solveLine(colBuf, p.cols[x]!, colOut)) return { s: 'contradiction', w: work };
      for (let y = 0; y < H; y++) if (colOut[y] !== colBuf[y]) { g[y * W + x] = colOut[y]!; rowDirty[y] = 1; more = true; }
    }
  }
  for (let i = 0; i < g.length; i++) if (g[i] === U) return { s: 'stuck', w: work };
  return { s: verify(p, g) ? 'solved' : 'contradiction', w: work };
}

function trial(p: Puz, g: Int8Array, cell: number, v: number, budget: number): { g: Int8Array; s: string; w: number } {
  const ng = g.slice();
  ng[cell] = v;
  const dr = new Uint8Array(p.h), dc = new Uint8Array(p.w);
  dr[(cell / p.w) | 0] = 1; dc[cell % p.w] = 1;
  const r = lineSolve(p, ng, budget, dr, dc);
  return { g: ng, s: r.s, w: r.w };
}

// Full probing: every unknown cell tried both ways until a full pass moves
// nothing. Keeps whatever it settles even if the work cap stops it mid-pass.
function probe(p: Puz, g: Int8Array, budget: number): { s: string; w: number } {
  let work = 0;
  let r = lineSolve(p, g, budget);
  work += r.w;
  if (r.s !== 'stuck' || work > budget) return { s: r.s, w: work };
  for (let moved = true; moved;) {
    moved = false;
    for (let cell = 0; cell < g.length; cell++) {
      if (g[cell] !== U) continue;
      const a = trial(p, g, cell, F, budget - work);
      work += a.w;
      if (a.s === 'solved') { g.set(a.g); return { s: 'solved', w: work }; }
      const b = trial(p, g, cell, E, budget - work);
      work += b.w;
      if (work > budget) return { s: 'stuck', w: work };
      if (b.s === 'solved' && a.s === 'contradiction') { g.set(b.g); return { s: 'solved', w: work }; }
      if (a.s === 'contradiction' && b.s === 'contradiction') return { s: 'contradiction', w: work };
      let changed = false;
      if (a.s === 'contradiction') { g.set(b.g); changed = true; }
      else if (b.s === 'contradiction') { g.set(a.g); changed = true; }
      else {
        for (let i = 0; i < g.length; i++) {
          if (g[i] === U && a.g[i] !== U && a.g[i] === b.g[i]) { g[i] = a.g[i]!; changed = true; }
        }
        if (changed) {
          r = lineSolve(p, g, budget - work);
          work += r.w;
          if (r.s !== 'stuck') return { s: r.s, w: work };
        }
      }
      if (changed) moved = true;
    }
  }
  return { s: 'stuck', w: work };
}

function countUnk(g: Int8Array): number {
  let n = 0;
  for (const c of g) if (c === U) n++;
  return n;
}

// First unknown cell of the line (row or column) with the fewest unknowns.
function branchCell(p: Puz, g: Int8Array): number {
  const W = p.w, H = p.h;
  let best = -1, bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0, first = -1;
    for (let x = 0; x < W; x++) if (g[y * W + x] === U) { n++; if (first < 0) first = y * W + x; }
    if (n > 0 && n < bestCount) { bestCount = n; best = first; }
  }
  for (let x = 0; x < W; x++) {
    let n = 0, first = -1;
    for (let y = 0; y < H; y++) if (g[y * W + x] === U) { n++; if (first < 0) first = y * W + x; }
    if (n > 0 && n < bestCount) { bestCount = n; best = first; }
  }
  return best;
}

// Iterative DFS (explicit stack: recursion would overflow the call stack at
// depth ~4000). Settle a node by probing when it is the root or few cells
// are unknown, else by line solving alone. Returns the solution, or null
// with the root-probed partial grid as the fallback answer.
function search(p: Puz, budget: number): { sol: Int8Array | null; fallback: Int8Array } {
  const fallback = new Int8Array(p.w * p.h);
  let work = 0, out = false, sol: Int8Array | null = null;
  const settle = (g: Int8Array, isRoot: boolean): string => {
    const r = isRoot || countUnk(g) <= PROBE_MAX_UNKNOWN
      ? probe(p, g, budget - work)
      : lineSolve(p, g, budget - work);
    work += r.w;
    if (work > budget) out = true;
    return r.s;
  };
  const stack: { g: Int8Array; root: boolean }[] = [{ g: fallback, root: true }];
  while (stack.length > 0 && !sol && !out) {
    const { g, root } = stack.pop()!;
    const st = settle(g, root);
    if (out || st === 'contradiction') continue;
    if (st === 'solved') { sol = g; break; }
    const cell = branchCell(p, g);
    for (let oi = 1; oi >= 0; oi--) {
      const ng = g.slice();
      ng[cell] = oi === 0 ? F : E;
      stack.push({ g: ng, root: false });
    }
  }
  return { sol, fallback };
}

function readPuzzle(text: string): Puz {
  const lines = text.trim().split('\n');
  const [w, h] = lines[0]!.split(' ').map(Number);
  const clue = (l: string) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return {
    w: w!, h: h!,
    rows: lines.slice(1, 1 + h!).map(clue),
    cols: lines.slice(1 + h!, 1 + h! + w!).map(clue),
  };
}

function gridText(p: Puz, g: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < p.h; y++) {
    let row = '';
    for (let x = 0; x < p.w; x++) row += g[y * p.w + x] === F ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Per-puzzle work budget in line solves. Probing to completion settles the
// small and mid-size puzzles almost fully; the largest tier is capped low
// because probing there settles ~nothing and the search tree is out of reach.
function budgetFor(p: Puz): number {
  const cells = p.w * p.h;
  if (cells <= 600) return 200000;
  if (cells <= 1300) return 200000;
  if (cells <= 2100) return 300000;
  return 50000;
}

const ids = readdirSync(I).sort();
const jobs = ids.map((id) => {
  const p = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  return { id, p };
}).sort((a, b) => a.p.w * a.p.h - b.p.w * b.p.h);

for (const { id, p } of jobs) {
  const { sol, fallback } = search(p, budgetFor(p));
  // Always write a valid answer file, solved or best partial grid.
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(p, sol ?? fallback));
}
