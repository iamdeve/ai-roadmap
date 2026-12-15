// Flat 2D diagrams for lesson steps, returned as HTML strings.
// They draw the real thing: a table with a header row, a terminal with the
// exact output, a chart with axes. Styles live in app.css under `.dv`.

import { esc } from '../engine/measure';
import { highlightLine } from '../app/highlight';
import type { Lang } from './types';

/** Colour roles. keep = passes, drop = filtered out, hot = look here,
 *  a / b = two groups, null = missing value. */
export type Tone = '' | 'keep' | 'drop' | 'hot' | 'a' | 'b' | 'null';

type Cell = string | number | null;

const t = (tone: Tone | undefined) => (tone ? ` t-${tone}` : '');

export interface TableSpec {
  title: string;
  /** Small text after the title, e.g. "6 rows". */
  sub?: string;
  cols: string[];
  /** Column types, shown under the header. */
  types?: string[];
  /** Index of the primary-key column. */
  key?: number;
  rows: Cell[][];
  rowTone?: (i: number) => Tone;
  colTone?: (j: number) => Tone;
  cellTone?: (i: number, j: number) => Tone;
  /** An extra column that explains each row, e.g. "5 ≥ 4 ✓". */
  check?: { head: string; cell: (i: number) => string; tone?: (i: number) => Tone };
  /** A label in front of each row, e.g. a rank. */
  lead?: (i: number) => string;
  /** Draw a cut line after this many rows. */
  cutAfter?: number;
  cutLabel?: string;
  /** Leave a gap after these row indexes (to show groups). */
  gapAfter?: number[];
  caption?: string;
  /** Stagger the rows in. */
  wave?: boolean;
}

export function table(s: TableSpec): string {
  const head = s.cols.map((c, j) => `<th class="${t(s.colTone?.(j))}">${esc(c)}${j === s.key ? '<span class="pk">key</span>' : ''}${
    s.types ? `<small>${esc(s.types[j])}</small>` : ''}</th>`).join('');
  const body = s.rows.map((r, i) => {
    const cells = r.map((v, j) => {
      const tone = s.cellTone?.(i, j) || s.colTone?.(j) || (v === null ? 'null' : '');
      return `<td class="${t(tone)}">${v === null ? 'NULL' : esc(String(v))}</td>`;
    }).join('');
    const check = s.check ? `<td class="chk${t(s.check.tone?.(i))}">${s.check.cell(i)}</td>` : '';
    const lead = s.lead ? `<td class="lead">${esc(s.lead(i))}</td>` : '';
    const cut = s.cutAfter === i + 1 ? ' cut' : '';
    const gap = s.gapAfter?.includes(i) ? ' gap' : '';
    const style = s.wave ? ` style="--i:${i}"` : '';
    return `<tr class="${t(s.rowTone?.(i))}${cut}${gap}"${style}>${lead}${cells}${check}</tr>`;
  }).join('');
  const cutNote = s.cutAfter !== undefined && s.cutLabel ? `<div class="cut-note">✂ ${esc(s.cutLabel)}</div>` : '';
  return `<figure class="tbl">
    <figcaption><b>${esc(s.title)}</b>${s.sub ? `<span>${esc(s.sub)}</span>` : ''}</figcaption>
    <table><thead><tr>${s.lead ? '<th class="lead"></th>' : ''}${head}${s.check ? `<th class="chk">${esc(s.check.head)}</th>` : ''}</tr></thead>
    <tbody>${body}</tbody></table>${cutNote}
    ${s.caption ? `<p class="cap">${s.caption}</p>` : ''}
  </figure>`;
}

/** The query this step runs, highlighted. */
export function query(sql: string, label = 'Query'): string {
  const lines = sql.split('\n').map((l) => highlightLine(l, 'sql')).join('\n');
  return `<div class="qry"><span>${esc(label)}</span><pre>${lines}</pre></div>`;
}

/** Code in a dark box (Python or SQL). */
export function code(src: string, lang: Lang = 'python', label = 'Code'): string {
  const lines = src.split('\n').map((l) => highlightLine(l, lang)).join('\n');
  return `<div class="term code-box"><div class="term-top"><span>${esc(label)}</span></div><pre>${lines}</pre></div>`;
}

/** A terminal with the real output. `tone` tints single lines. */
export function output(text: string, o: { title?: string; tone?: (i: number) => Tone } = {}): string {
  const lines = text.split('\n').map((l, i) => `<span class="ol${t(o.tone?.(i))}">${esc(l) || ' '}</span>`).join('');
  return `<div class="term"><div class="term-top"><i></i><i></i><i></i><span>${esc(o.title ?? 'Output')}</span></div><pre>${lines}</pre></div>`;
}

/** An arrow between two parts, with an optional label. */
export function arrow(label = '', down = false): string {
  return `<div class="arr${down ? ' down' : ''}"><span>${esc(label)}</span><svg viewBox="0 0 40 16"><path d="M2 8h34M30 3l6 5-6 5"/></svg></div>`;
}

export const row = (...parts: string[]) => `<div class="dv-row">${parts.join('')}</div>`;
export const col = (...parts: string[]) => `<div class="dv-col">${parts.join('')}</div>`;

/** A short highlighted remark inside the diagram. */
export const callout = (html: string, tone: Tone = 'hot') => `<p class="callout${t(tone)}">${html}</p>`;

export interface Point { x: number; y: number; label: string; tone?: Tone; side?: 'left' | 'right' | 'above' }

/** A scatter chart with real axes, ticks and labels. */
export function scatter(o: {
  points: Point[];
  query?: Point;
  /** Draw dashed lines from the query to these labels. */
  links?: string[];
  xMax: number;
  yMax: number;
  xLabel: string;
  yLabel: string;
  tick: number;
}): string {
  const W = 420, H = 300, L = 46, B = 36, R = 16, T = 14;
  const sx = (x: number) => L + (x / o.xMax) * (W - L - R);
  const sy = (y: number) => H - B - (y / o.yMax) * (H - B - T);
  let g = '';
  for (let v = 0; v <= o.xMax; v += o.tick) {
    g += `<line class="grid" x1="${sx(v)}" y1="${sy(0)}" x2="${sx(v)}" y2="${sy(o.yMax)}"/><text class="tk" x="${sx(v)}" y="${H - B + 16}">${v}</text>`;
  }
  for (let v = 0; v <= o.yMax; v += o.tick) {
    g += `<line class="grid" x1="${sx(0)}" y1="${sy(v)}" x2="${sx(o.xMax)}" y2="${sy(v)}"/><text class="tk" x="${L - 8}" y="${sy(v)}" text-anchor="end">${v}</text>`;
  }
  g += `<line class="ax" x1="${sx(0)}" y1="${sy(0)}" x2="${sx(o.xMax)}" y2="${sy(0)}"/><line class="ax" x1="${sx(0)}" y1="${sy(0)}" x2="${sx(0)}" y2="${sy(o.yMax)}"/>`;
  g += `<text class="al" x="${(L + W - R) / 2}" y="${H - 4}">${esc(o.xLabel)}</text>`;
  g += `<text class="al" transform="translate(12 ${(T + H - B) / 2}) rotate(-90)">${esc(o.yLabel)}</text>`;
  const q = o.query;
  if (q) {
    o.points.filter((p) => o.links?.includes(p.label)).forEach((p) => {
      g += `<line class="lk" x1="${sx(q.x)}" y1="${sy(q.y)}" x2="${sx(p.x)}" y2="${sy(p.y)}"/>`;
    });
  }
  o.points.forEach((p) => {
    const side = p.side ?? (sx(p.x) < W - 110 ? 'right' : 'left');
    const [dx, dy, anchor] = side === 'above' ? [0, -14, 'middle'] : side === 'right' ? [10, 0, 'start'] : [-10, 0, 'end'];
    g += `<g class="pt${t(p.tone)}"><circle cx="${sx(p.x)}" cy="${sy(p.y)}" r="6"/><text x="${sx(p.x) + dx}" y="${sy(p.y) + dy}" text-anchor="${anchor}">${esc(p.label)}</text></g>`;
  });
  if (q) g += `<g class="pt q"><rect x="${sx(q.x) - 7}" y="${sy(q.y) - 7}" width="14" height="14" rx="3"/><text x="${sx(q.x) + 12}" y="${sy(q.y) - 12}">${esc(q.label)}</text></g>`;
  return `<figure class="chart"><svg viewBox="0 0 ${W} ${H}" role="img">${g}</svg></figure>`;
}

export interface CellsSpec {
  title: string;
  sub?: string;
  /** Values as Python prints them, e.g. "'the'" or "0.92". */
  items: (string | number)[];
  tone?: (i: number) => Tone;
  /** Show the index under each cell (default true). */
  index?: boolean;
  /** Also show the negative index (-1 is the last). */
  neg?: boolean;
  /** Leave a gap after these indexes (to show groups). */
  gapAfter?: number[];
  /** Narrow boxes, for long rows (16 items). */
  small?: boolean;
  caption?: string;
}

/** A Python list drawn as a row of boxes, with the index under each box. */
export function cells(s: CellsSpec): string {
  const n = s.items.length;
  const boxes = s.items.map((v, i) => `<div class="cell${t(s.tone?.(i))}${s.gapAfter?.includes(i) ? ' gap' : ''}" style="--i:${i}">
    <b>${esc(String(v))}</b>${s.index === false ? '' : `<small>${i}</small>`}${s.neg ? `<small class="neg">${i - n}</small>` : ''}</div>`).join('');
  return `<figure class="cells${s.small ? ' sm' : ''}">
    <figcaption><b>${esc(s.title)}</b>${s.sub ? `<span>${esc(s.sub)}</span>` : ''}</figcaption>
    <div class="cells-row">${boxes}</div>
    ${s.caption ? `<p class="cap">${s.caption}</p>` : ''}
  </figure>`;
}

/** Names on the left, each pointing at a list object on the right. */
export function refs(objs: { names: string[]; items: (string | number)[]; label: string; tone?: Tone; cellTone?: (i: number) => Tone }[]): string {
  return `<div class="refs">${objs.map((o) => `<div class="ref${t(o.tone)}">
    <div class="ref-names">${o.names.map((nm) => `<span>${esc(nm)}</span>`).join('')}</div>
    <svg class="ref-arr" viewBox="0 0 48 ${o.names.length * 34}">${o.names.map((_, k) => {
      const y = 17 + k * 34, my = (o.names.length * 34) / 2;
      return `<path d="M2 ${y} C 24 ${y}, 24 ${my}, 40 ${my}"/>`;
    }).join('')}<path d="M35 ${(o.names.length * 34) / 2 - 5}l6 5-6 5"/></svg>
    <div class="ref-obj"><em>${esc(o.label)}</em><div class="cells-row">${o.items.map((v, i) => `<div class="cell${t(o.cellTone?.(i))}"><b>${esc(String(v))}</b></div>`).join('')}</div></div>
  </div>`).join('')}</div>`;
}

type XY = [number, number];

export interface PlaneSpec {
  /** Range shown on both axes, e.g. [-2, 4]. */
  x: XY;
  y: XY;
  /** Arrows; from the origin unless `from` is set. */
  arrows?: { to: XY; from?: XY; label?: string; /** Where the label goes (default: the tip). */ at?: XY; tone?: Tone; dash?: boolean; side?: 'left' | 'right' | 'above' | 'below' }[];
  points?: { at: XY; label?: string; tone?: Tone; ghost?: boolean; side?: 'left' | 'right' | 'above' | 'below'; /** Move the label up this many px (crowded ends). */ lift?: number }[];
  /** Filled shapes, e.g. a square before and after a matrix moves it. */
  polys?: { pts: XY[]; tone?: Tone; ghost?: boolean }[];
  /** Lines through the origin in direction `dir`, drawn across the whole plane. */
  lines?: { dir: XY; label?: string; tone?: Tone }[];
  /** Polylines through these points: a function's curve, a tangent, a chord. */
  paths?: { pts: XY[]; tone?: Tone; dash?: boolean; thin?: boolean }[];
  /** Pixel size of one unit. */
  unit?: number;
  /** Pixel size of one unit on the y axis (default: unit). */
  unitY?: number;
  /** Grid spacing in units (default 1). */
  step?: number;
  /** Grid spacing on the y axis (default: step). */
  stepY?: number;
  /** Extra room on the left for wide y labels such as 0.25 (default 18). */
  padL?: number;
  title?: string;
  caption?: string;
}

/** Sample y = f(x) from a to b, for `plane({ paths })`. */
export const fn = (f: (x: number) => number, a: number, b: number, n = 60): XY[] =>
  Array.from({ length: n + 1 }, (_, i) => { const x = a + ((b - a) * i) / n; return [x, f(x)] as XY; });

/** A coordinate plane with a grid, axes, and arrows from the origin. */
export function plane(s: PlaneSpec): string {
  const u = s.unit ?? 44, uy = s.unitY ?? u, pad = 18, st = s.step ?? 1, sty = s.stepY ?? st;
  const ticks = (r: XY, k: number) => Array.from({ length: Math.round((r[1] - r[0]) / k) + 1 }, (_, i) => +(r[0] + i * k).toFixed(4));
  const pl = s.padL ?? pad;
  const W = (s.x[1] - s.x[0]) * u + pl + pad, H = (s.y[1] - s.y[0]) * uy + pad * 2;
  const px = (x: number) => pl + (x - s.x[0]) * u;
  const py = (y: number) => pad + (s.y[1] - y) * uy;
  // Axes cross at 0, or at the nearest edge when 0 is outside the range.
  const ox = Math.min(Math.max(0, s.x[0]), s.x[1]), oy = Math.min(Math.max(0, s.y[0]), s.y[1]);
  let g = '';
  for (const x of ticks(s.x, st)) g += `<line class="grid" x1="${px(x)}" y1="${py(s.y[0])}" x2="${px(x)}" y2="${py(s.y[1])}"/>`;
  for (const y of ticks(s.y, sty)) g += `<line class="grid" x1="${px(s.x[0])}" y1="${py(y)}" x2="${px(s.x[1])}" y2="${py(y)}"/>`;
  g += `<line class="ax" x1="${px(s.x[0])}" y1="${py(oy)}" x2="${px(s.x[1])}" y2="${py(oy)}"/><line class="ax" x1="${px(ox)}" y1="${py(s.y[0])}" x2="${px(ox)}" y2="${py(s.y[1])}"/>`;
  for (const x of ticks(s.x, st)) if (x) g += `<text class="tk" x="${px(x)}" y="${py(oy) + 11}">${x}</text>`;
  for (const y of ticks(s.y, sty)) if (y) g += `<text class="tk" x="${px(ox) - 9}" y="${py(y)}">${y}</text>`;
  s.lines?.forEach((l) => {
    const k = Math.max(s.x[1] - s.x[0], s.y[1] - s.y[0]) * 2;
    const [dx, dy] = l.dir;
    g += `<g class="ln${t(l.tone)}"><line x1="${px(-dx * k)}" y1="${py(-dy * k)}" x2="${px(dx * k)}" y2="${py(dy * k)}"/></g>`;
  });
  const lab = (x: number, y: number, text: string, side: string, tone?: Tone, lift = 0) => {
    const [ox, oy, anchor] = side === 'left' ? [-8, 0, 'end'] : side === 'above' ? [0, -12, 'middle'] : side === 'below' ? [0, 14, 'middle'] : [8, 0, 'start'];
    return `<text class="lb${t(tone)}" x="${px(x) + ox}" y="${py(y) + oy - lift}" text-anchor="${anchor}">${esc(text)}</text>`;
  };
  s.paths?.forEach((c) => {
    g += `<polyline class="cv${t(c.tone)}${c.dash ? ' dash' : ''}${c.thin ? ' thin' : ''}" points="${c.pts.map(([x, y]) => `${px(x).toFixed(1)},${py(y).toFixed(1)}`).join(' ')}"/>`;
  });
  s.polys?.forEach((q) => {
    g += `<polygon class="pg${t(q.tone)}${q.ghost ? ' ghost' : ''}" points="${q.pts.map(([x, y]) => `${px(x)},${py(y)}`).join(' ')}"/>`;
  });
  s.points?.forEach((p) => {
    g += `<circle class="pp${t(p.tone)}${p.ghost ? ' ghost' : ''}" cx="${px(p.at[0])}" cy="${py(p.at[1])}" r="${p.ghost ? 3.5 : 5}"/>`;
    if (p.label) g += lab(p.at[0], p.at[1], p.label, p.side ?? 'right', p.tone, p.lift);
  });
  s.arrows?.forEach((a) => {
    const [fx, fy] = a.from ?? [0, 0];
    const x1 = px(fx), y1 = py(fy), x2 = px(a.to[0]), y2 = py(a.to[1]);
    const ang = Math.atan2(y2 - y1, x2 - x1), h = 9;
    const hx = (d: number) => x2 - h * Math.cos(ang + d), hy = (d: number) => y2 - h * Math.sin(ang + d);
    g += `<g class="va${t(a.tone)}${a.dash ? ' dash' : ''}"><line x1="${x1}" y1="${y1}" x2="${x2 - 4 * Math.cos(ang)}" y2="${y2 - 4 * Math.sin(ang)}"/>
      <path d="M${x2} ${y2}L${hx(0.45)} ${hy(0.45)}L${hx(-0.45)} ${hy(-0.45)}Z"/></g>`;
    if (a.label) g += lab((a.at ?? a.to)[0], (a.at ?? a.to)[1], a.label, a.side ?? 'right', a.tone);
  });
  return `<figure class="plane">${s.title ? `<figcaption><b>${esc(s.title)}</b></figcaption>` : ''}
    <svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img">${g}</svg>
    ${s.caption ? `<p class="cap">${s.caption}</p>` : ''}</figure>`;
}

/** A grid of small squares, one per item (e.g. 100 emails), coloured by tone. */
export function dots(s: { title: string; sub?: string; n: number; cols: number; tone?: (i: number) => Tone; mark?: (i: number) => string; caption?: string }): string {
  const ds = Array.from({ length: s.n }, (_, i) => `<i class="dot${t(s.tone?.(i))}" style="--i:${i}">${esc(s.mark?.(i) ?? '')}</i>`).join('');
  return `<figure class="cells dots">
    <figcaption><b>${esc(s.title)}</b>${s.sub ? `<span>${esc(s.sub)}</span>` : ''}</figcaption>
    <div class="dots-grid" style="--c:${s.cols}">${ds}</div>
    ${s.caption ? `<p class="cap">${s.caption}</p>` : ''}
  </figure>`;
}

/** A small horizontal bar for a table cell: `share` from 0 to 1. */
export const bar = (share: number, text: string, tone: Tone = '') =>
  `<span class="ibar${t(tone)}"><i style="width:${Math.round(share * 110)}px"></i>${esc(text)}</span>`;

/** Two overlapping circles, with the items that sit only in A, in both, and only in B. */
export function venn(s: { a: string; b: string; onlyA: string[]; both: string[]; onlyB: string[]; title?: string; caption?: string }): string {
  const W = 340, H = 210, r = 92, cy = 112, ca = 118, cb = 222;
  const list = (xs: string[], x: number, cls: string) => xs.map((w, i) =>
    `<text class="vi ${cls}" x="${x}" y="${cy + (i - (xs.length - 1) / 2) * 20}">${esc(w)}</text>`).join('');
  const g = `<circle class="vc va" cx="${ca}" cy="${cy}" r="${r}"/><circle class="vc vb" cx="${cb}" cy="${cy}" r="${r}"/>
    <text class="vn va" x="${ca - 54}" y="${cy - r + 6}">${esc(s.a)}</text><text class="vn vb" x="${cb + 54}" y="${cy - r + 6}">${esc(s.b)}</text>
    ${list(s.onlyA, ca - 42, 'va')}${list(s.both, (ca + cb) / 2, 'vab')}${list(s.onlyB, cb + 42, 'vb')}`;
  return `<figure class="plane venn">${s.title ? `<figcaption><b>${esc(s.title)}</b></figcaption>` : ''}
    <svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img">${g}</svg>
    ${s.caption ? `<p class="cap">${s.caption}</p>` : ''}</figure>`;
}

export interface GraphNode {
  id: string; x: number; y: number;
  /** Text in the node (default: id). */
  label?: string;
  tone?: Tone;
  /** Draw a rounded box this wide instead of a circle. */
  box?: number;
  /** Small text under the node, e.g. "degree 3". */
  sub?: string;
  /** Put `sub` above the node instead. */
  subUp?: boolean;
  /** Put `sub` to the right of the node (use when edges leave from the bottom). */
  subRight?: boolean;
  /** Faded, e.g. not reached yet. */
  dim?: boolean;
}
export interface GraphEdge {
  from: string; to: string; tone?: Tone; dir?: boolean; label?: string; dash?: boolean; dim?: boolean;
  /** Move the line sideways by this many px, so two edges between the same nodes sit side by side. */
  shift?: number;
}

/** Nodes and the edges between them, at pixel positions. */
export function graph(s: { nodes: GraphNode[]; edges: GraphEdge[]; w: number; h: number; r?: number; title?: string; caption?: string }): string {
  const r = s.r ?? 17, bh = 30;
  const by = Object.fromEntries(s.nodes.map((n) => [n.id, n]));
  /** Distance from a node's centre to its edge in direction (dx, dy). */
  const rim = (n: GraphNode, dx: number, dy: number) => {
    if (!n.box) return r + 2;
    const hw = n.box / 2 + 2, hh = bh / 2 + 2;
    return Math.min(dx ? hw / Math.abs(dx) : Infinity, dy ? hh / Math.abs(dy) : Infinity);
  };
  let g = '';
  s.edges.forEach((e) => {
    const p = by[e.from], q = by[e.to];
    const L = Math.hypot(q.x - p.x, q.y - p.y), dx = (q.x - p.x) / L, dy = (q.y - p.y) / L;
    const a = rim(p, dx, dy), b = rim(q, dx, dy) + (e.dir ? 2 : 0);
    const sx = -dy * (e.shift ?? 0), sy = dx * (e.shift ?? 0);
    const x1 = p.x + dx * a + sx, y1 = p.y + dy * a + sy, x2 = q.x - dx * b + sx, y2 = q.y - dy * b + sy;
    const head = e.dir ? (() => {
      const h = 9, ang = Math.atan2(dy, dx);
      const hx = (d: number) => x2 - h * Math.cos(ang + d), hy = (d: number) => y2 - h * Math.sin(ang + d);
      return `<path d="M${x2} ${y2}L${hx(0.45)} ${hy(0.45)}L${hx(-0.45)} ${hy(-0.45)}Z"/>`;
    })() : '';
    const end = e.dir ? 5 : 0;
    g += `<g class="ge${t(e.tone)}${e.dash ? ' dash' : ''}${e.dim ? ' dim' : ''}"><line x1="${x1}" y1="${y1}" x2="${x2 - dx * end}" y2="${y2 - dy * end}"/>${head}</g>`;
    if (e.label) {
      // Near-vertical edge: anchor the label beside the line so it does not sit on it.
      // A shifted edge puts its label on the side it was shifted to, away from its twin.
      const k = (e.shift ?? 0) > 0 ? -10 : 10, lx = dy * k, ly = -dx * k;
      const side = Math.abs(dy) > 0.8 ? ` style="text-anchor:${lx > 0 ? 'start' : 'end'}"` : '';
      g += `<text class="gl${t(e.tone)}"${side} x="${(x1 + x2) / 2 + lx}" y="${(y1 + y2) / 2 + ly}">${esc(e.label)}</text>`;
    }
  });
  s.nodes.forEach((n) => {
    const shape = n.box
      ? `<rect x="${n.x - n.box / 2}" y="${n.y - bh / 2}" width="${n.box}" height="${bh}" rx="8"/>`
      : `<circle cx="${n.x}" cy="${n.y}" r="${r}"/>`;
    g += `<g class="gn${t(n.tone)}${n.dim ? ' dim' : ''}">${shape}<text x="${n.x}" y="${n.y}">${esc(n.label ?? n.id)}</text></g>`;
    if (n.sub && n.subRight) g += `<text class="gs${t(n.tone)}" style="text-anchor:start;dominant-baseline:central" x="${n.x + (n.box ? n.box / 2 : r) + 8}" y="${n.y}">${esc(n.sub)}</text>`;
    else if (n.sub) g += `<text class="gs${t(n.tone)}" x="${n.x}" y="${n.y + ((n.box ? bh / 2 : r) + 12) * (n.subUp ? -1 : 1)}">${esc(n.sub)}</text>`;
  });
  return `<figure class="plane graph">${s.title ? `<figcaption><b>${esc(s.title)}</b></figcaption>` : ''}
    <svg viewBox="0 0 ${s.w} ${s.h}" width="${s.w}" height="${s.h}" role="img">${g}</svg>
    ${s.caption ? `<p class="cap">${s.caption}</p>` : ''}</figure>`;
}
