// where each cell goes. numbers in, numbers out: nothing is drawn here.

export type Point = [number, number];
type Blob = { p: Point[]; w: number; h: number };
export type Group = { at: Point[]; x: number; y: number; w: number };

const S3 = Math.sqrt(3);
const memo = new Map<string, Blob>();

// the n lattice places nearest the middle, for hexagons of radius 1
export function blob(n: number, wide = 1.12): Blob {
  const key = n + ":" + wide.toFixed(2);
  const known = memo.get(key);
  if (known) return known;
  if (!n) return { p: [], w: 0, h: 0 };
  const r = Math.ceil(Math.sqrt(n) * 1.2 * Math.max(wide, 1 / wide)) + 2;
  const all: [number, number, number][] = [];
  for (let j = -r; j <= r; j++)
    for (let i = -r; i <= r; i++) {
      const x = S3 * (i + (j & 1) / 2),
        y = 1.5 * j;
      all.push([x, y, (x / wide) ** 2 + (y * wide) ** 2 + 1e-4 * Math.atan2(y, x)]);
    }
  const p = all.sort((a, b) => a[2] - b[2]).slice(0, n),
    xs = p.map(q => q[0]),
    ys = p.map(q => q[1]);
  const x0 = Math.min(...xs) - S3 / 2,
    x1 = Math.max(...xs) + S3 / 2,
    y0 = Math.min(...ys) - 1,
    y1 = Math.max(...ys) + 1;
  const out: Blob = { p: p.map(q => [q[0] - (x0 + x1) / 2, q[1] - (y0 + y1) / 2]), w: x1 - x0, h: y1 - y0 };
  memo.set(key, out);
  return out;
}

export function one(n: number, W: number, H: number, max = 40): { R: number; at: Point[] } {
  const wide = Math.sqrt(Math.min(2.6, Math.max(1, W / H))),
    b = blob(n, wide),
    R = Math.min(max, W / b.w, H / b.h);
  return { R, at: b.p.map(q => [W / 2 + q[0] * R, H / 2 + q[1] * R]) };
}

export type GroupsOptions = { max?: number; words?: number; gap?: number; least?: number };
type Row = { row: [number, number][]; w: number; h: number };

// groups side by side, in as few rows as let the cells be biggest, with words under each
export function groups(sizes: number[], W: number, H: number, opt: GroupsOptions = {}): { R: number; g: Group[] } {
  const { max = 34, words = 48, gap = 30, least = 150 } = opt;
  const bs = sizes.map(n => blob(n)),
    N = bs.length,
    cuts: number[][] = [[N]];
  for (let a = 1; a < N; a++) {
    cuts.push([a, N]);
    for (let b = a + 1; b < N; b++) cuts.push([a, b, N]);
  }
  let best: { R: number; rows: Row[]; tall: number } | null = null;
  for (const cut of cuts)
    for (let R: number = best ? best.R + 0.25 : 5; R <= max; R += 0.25) {
      let i = 0,
        tall = (cut.length - 1) * 16,
        ok = true;
      const rows: Row[] = [];
      for (const end of cut) {
        const row: [number, number][] = [];
        let w = -gap,
          h = 0;
        for (; i < end; i++) {
          const cw = Math.max(least, bs[i].w * R);
          row.push([i, cw]);
          w += cw + gap;
          h = Math.max(h, bs[i].h * R);
        }
        if (w > W) ok = false;
        rows.push({ row, w, h });
        tall += h + words;
      }
      if (!ok || tall > H) break;
      best = { R, rows, tall };
    }
  if (!best && least > 110) return groups(sizes, W, H, { max, words, gap, least: least - 35 });
  if (!best) best = { R: 5, rows: [{ row: bs.map((_, i) => [i, W / N - gap]), w: W, h: 60 }], tall: 120 };
  const g: Group[] = [];
  let y = (H - best.tall) / 2;
  for (const r of best.rows) {
    let x = (W - r.w) / 2;
    for (const [i, cw] of r.row) {
      const cx = x + cw / 2,
        cy = y + r.h - (bs[i].h * best.R) / 2; // stand on one line, right above their words
      const R = best.R;
      g[i] = { at: bs[i].p.map(q => [cx + q[0] * R, cy + q[1] * R]), x: cx, y: y + r.h + 8, w: cw + gap };
      x += cw + gap;
    }
    y += r.h + words + 16;
  }
  return { R: best.R, g };
}
