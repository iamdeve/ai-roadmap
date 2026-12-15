// The shape library. Each shape draws itself at the origin; the stage moves it
// into place. A shape lists the props that change its geometry (`geom`): when
// one of them changes, the stage redraws its markup; position, scale and
// opacity are applied as transforms and never need a redraw.

import {
  type Box, type Iso, type V2,
  boxOf, circleFootprint, hull, lift, pathOf, prismFaces, r2, roundedFootprint,
} from './iso';
import { LABEL_FONT, esc, textWidth } from './measure';

export type Props = Record<string, any>;
export type Layer = 'floor' | 'under' | 'main' | 'top';

export interface RenderCtx {
  iso: Iso;
  /** `url(#…)` for one of the stage's own defs (soft, dots, ball). */
  ref(name: string): string;
}

export interface Shape {
  defaults: Props;
  geom: string[];
  layer: Layer;
  /** Enter animation used when a lesson does not name one. */
  enter: 'fade' | 'drop' | 'grow' | 'pop';
  /** Prop that a `grow` enter animates up from 0. */
  grows?: string;
  render(p: Props, c: RenderCtx): string;
  /** Bounding box in screen units, relative to the actor's projected position. */
  bounds(p: Props, c: RenderCtx): Box;
  /** Painter's order inside a layer: larger draws later (in front). */
  depth(p: Props): number;
}

const footDepth = (p: Props, w: number, d: number) => p.x + p.y + (w + d) / 2 + (p.z ?? 0) * 0.35;

const shadowPath = (c: RenderCtx, foot: [number, number][]) =>
  `<path class="shadow" filter="${c.ref('soft')}" d="${pathOf(lift(c.iso, foot, 0))}"/>`;

function faceText(c: RenderCtx, face: 'top' | 'left' | 'right', at: V2, text: string, cls = 'lbl') {
  if (!text) return '';
  return `<text class="${cls}" transform="${c.iso.onFace[face](at)}">${esc(String(text))}</text>`;
}

// ---------------------------------------------------------------- block
// A box. Labels sit on one face. `pattern` adds a dot texture to the right face.
const block: Shape = {
  defaults: { w: 24, d: 24, h: 24, label: '', face: 'left', pattern: false, top: '' },
  geom: ['w', 'd', 'h', 'label', 'face', 'pattern', 'top'],
  layer: 'main',
  enter: 'drop',
  grows: 'h',
  render(p, c) {
    const { w, d } = p;
    const h = Math.max(0, p.h);
    const f = prismFaces(c.iso, w, d, h);
    let out = shadowPath(c, roundedFootprint(w, d, 0));
    if (h > 0.4) {
      out += `<path class="f-left" d="${pathOf(f.left)}"/>`;
      out += `<path class="f-right" d="${pathOf(f.right)}"/>`;
      if (p.pattern) out += `<path class="f-pat" fill="${c.ref('dots')}" d="${pathOf(f.right)}"/>`;
    }
    out += `<path class="f-top" d="${pathOf(f.top)}"/>`;
    if (p.label && (p.face === 'top' || h > 7)) out += faceText(c, p.face, f.center[p.face as 'top'], p.label);
    if (p.top) out += faceText(c, 'top', f.center.top, p.top, 'lbl lbl-on-top');
    return out;
  },
  bounds(p, c) {
    return boxOf([...prismFaces(c.iso, p.w, p.d, Math.max(0, p.h)).top, ...prismFaces(c.iso, p.w, p.d, 0).top]);
  },
  depth: (p) => footDepth(p, p.w, p.d),
};

// ---------------------------------------------------------------- slab
// A thin rounded plate: floor tiles, cards, documents (`lines` draws text rows).
const slab: Shape = {
  defaults: { w: 40, d: 28, t: 4, r: 5, label: '', lines: 0, flat: false },
  geom: ['w', 'd', 't', 'r', 'label', 'lines', 'flat'],
  layer: 'main',
  enter: 'drop',
  render(p, c) {
    const foot = roundedFootprint(p.w, p.d, p.r);
    const bottom = lift(c.iso, foot, 0);
    const top = lift(c.iso, foot, p.t);
    let out = shadowPath(c, foot);
    if (p.t > 0.3) out += `<path class="f-side" d="${pathOf(hull([...bottom, ...top]))}"/>`;
    out += `<path class="f-top" d="${pathOf(top)}"/>`;
    const n = Math.max(0, Math.round(p.lines));
    for (let i = 0; i < n; i += 1) {
      const y = p.d * (0.22 + (0.6 * i) / Math.max(1, n - 1));
      const end = i === n - 1 && n > 1 ? 0.55 : 0.82;
      const a = c.iso.project(p.w * 0.16, y, p.t);
      const b = c.iso.project(p.w * end, y, p.t);
      out += `<path class="f-line" d="${pathOf([a, b], false)}"/>`;
    }
    if (p.label) {
      // Upright text reads better; `flat: true` lays it on the plate instead.
      const at = c.iso.project(p.w / 2, p.d / 2, p.t);
      out += p.flat
        ? faceText(c, 'top', at, p.label, 'lbl lbl-on-top')
        : `<text class="lbl lbl-screen lbl-on-top" x="${r2(at[0])}" y="${r2(at[1])}">${esc(String(p.label))}</text>`;
    }
    return out;
  },
  bounds(p, c) {
    const foot = roundedFootprint(p.w, p.d, p.r, 2);
    return boxOf([...lift(c.iso, foot, 0), ...lift(c.iso, foot, p.t)]);
  },
  depth: (p) => footDepth(p, p.w, p.d),
};

// ---------------------------------------------------------------- cylinder
// Databases, tanks, stacks of disks. `bands` draws rings around the body.
function frontArc(c: RenderCtx, r: number, z: number): V2[] {
  const pts: V2[] = [];
  for (let i = 0; i <= 24; i += 1) {
    const t = (-45 + (180 * i) / 24) * (Math.PI / 180);
    pts.push(c.iso.project(r + r * Math.cos(t), r + r * Math.sin(t), z));
  }
  return pts;
}

const cylinder: Shape = {
  defaults: { r: 16, h: 30, label: '', bands: 0 },
  geom: ['r', 'h', 'label', 'bands'],
  layer: 'main',
  enter: 'drop',
  grows: 'h',
  render(p, c) {
    const foot = circleFootprint(p.r);
    const h = Math.max(0, p.h);
    const bottom = lift(c.iso, foot, 0);
    const top = lift(c.iso, foot, h);
    let out = shadowPath(c, foot);
    out += `<path class="f-left" d="${pathOf(hull([...bottom, ...top]))}"/>`;
    out += `<path class="f-shine" d="${pathOf(hull([...bottom, ...top]))}" fill="${c.ref('shine')}"/>`;
    const bands = Math.max(0, Math.round(p.bands));
    for (let i = 1; i <= bands; i += 1) {
      out += `<path class="f-band" d="${pathOf(frontArc(c, p.r, (h * i) / (bands + 1)), false)}"/>`;
    }
    out += `<path class="f-top" d="${pathOf(top)}"/>`;
    if (p.label) {
      const [x, y] = c.iso.project(p.r, p.r, h / 2);
      out += `<text class="lbl lbl-screen" x="${r2(x)}" y="${r2(y + p.r * c.iso.sy * 0.6)}">${esc(String(p.label))}</text>`;
    }
    return out;
  },
  bounds(p, c) {
    const foot = circleFootprint(p.r, 16);
    return boxOf([...lift(c.iso, foot, 0), ...lift(c.iso, foot, Math.max(0, p.h))]);
  },
  depth: (p) => footDepth(p, p.r * 2, p.r * 2),
};

// ---------------------------------------------------------------- sphere
// Neurons, tokens, graph nodes. `r` is in screen units; the ball rests on z.
const sphere: Shape = {
  defaults: { r: 12, label: '' },
  geom: ['r', 'label'],
  layer: 'main',
  enter: 'pop',
  render(p, c) {
    const r = p.r;
    const sh = `<ellipse class="shadow" filter="${c.ref('soft')}" cx="0" cy="0" rx="${r2(r * 0.95)}" ry="${r2(r * 0.95 * c.iso.sy / c.iso.cx)}"/>`;
    let out = sh + `<circle class="f-ball" cx="0" cy="${r2(-r)}" r="${r2(r)}"/>`;
    out += `<circle class="f-gloss" cx="0" cy="${r2(-r)}" r="${r2(r)}" fill="${c.ref('ball')}"/>`;
    if (p.label) out += `<text class="lbl lbl-ball" x="0" y="${r2(-r)}">${esc(String(p.label))}</text>`;
    return out;
  },
  bounds: (p) => [-p.r, -2 * p.r, p.r, p.r * 0.5],
  depth: (p) => p.x + p.y + (p.z ?? 0) * 0.35,
};

// ---------------------------------------------------------------- arrow
// A straight 3D arrow from (x, y, z) to (x2, y2, z2). `gap` trims both ends.
const arrow: Shape = {
  defaults: { x2: 0, y2: 0, z2: 0, gap: 0, gap2: null, dash: false, head: true, bend: 0 },
  geom: ['x', 'y', 'z', 'x2', 'y2', 'z2', 'gap', 'gap2', 'dash', 'head', 'bend'],
  layer: 'under',
  enter: 'fade',
  render(p, c) {
    const b = c.iso.project(p.x2 - p.x, p.y2 - p.y, (p.z2 ?? 0) - (p.z ?? 0));
    const len = Math.hypot(b[0], b[1]);
    if (len < 1) return '';
    const ux = b[0] / len, uy = b[1] / len;
    const g1 = p.gap, g2 = p.gap2 ?? p.gap;
    const s: V2 = [ux * g1, uy * g1];
    const e: V2 = [b[0] - ux * g2, b[1] - uy * g2];
    const head = p.head ? 7 : 0;
    const shaftEnd: V2 = [e[0] - ux * head * 0.8, e[1] - uy * head * 0.8];
    let d: string;
    if (p.bend) {
      const mx = (s[0] + shaftEnd[0]) / 2 - uy * p.bend, my = (s[1] + shaftEnd[1]) / 2 + ux * p.bend;
      d = `M${r2(s[0])} ${r2(s[1])}Q${r2(mx)} ${r2(my)} ${r2(shaftEnd[0])} ${r2(shaftEnd[1])}`;
    } else d = pathOf([s, shaftEnd], false);
    let out = `<path class="a-line${p.dash ? ' a-dash' : ''}" d="${d}"/>`;
    if (head) {
      let hx = ux, hy = uy;
      if (p.bend) {
        const mx = (s[0] + shaftEnd[0]) / 2 - uy * p.bend, my = (s[1] + shaftEnd[1]) / 2 + ux * p.bend;
        const l = Math.hypot(e[0] - mx, e[1] - my) || 1;
        hx = (e[0] - mx) / l; hy = (e[1] - my) / l;
      }
      const base: V2 = [e[0] - hx * head, e[1] - hy * head];
      out += `<path class="a-head" d="${pathOf([e, [base[0] - hy * head * 0.55, base[1] + hx * head * 0.55], [base[0] + hy * head * 0.55, base[1] - hx * head * 0.55]])}"/>`;
    }
    return out;
  },
  bounds(p, c) {
    const b = c.iso.project(p.x2 - p.x, p.y2 - p.y, (p.z2 ?? 0) - (p.z ?? 0));
    return boxOf([[0, 0], b]);
  },
  depth: (p) => Math.min(p.x + p.y, p.x2 + p.y2),
};

// ---------------------------------------------------------------- tag
// A screen-space callout pinned to a 3D point: dot, leader line, pill.
const TAG_H = 24;
function tagBox(p: Props): { x: number; y: number; w: number; lx: number; ly: number } {
  const w = Math.ceil(textWidth(String(p.text), LABEL_FONT)) + 22;
  const dist = p.dist;
  switch (p.side) {
    case 'left': return { x: -dist - w, y: -TAG_H / 2, w, lx: -dist, ly: 0 };
    case 'top': return { x: -w / 2, y: -dist - TAG_H, w, lx: 0, ly: -dist };
    case 'bottom': return { x: -w / 2, y: dist, w, lx: 0, ly: dist };
    default: return { x: dist, y: -TAG_H / 2, w, lx: dist, ly: 0 };
  }
}

const tag: Shape = {
  defaults: { text: '', side: 'right', dist: 30, tone: 'ink' },
  geom: ['text', 'side', 'dist'],
  layer: 'top',
  enter: 'pop',
  render(p) {
    if (!p.text) return '';
    const b = tagBox(p);
    return `<path class="t-lead" d="M0 0L${r2(b.lx)} ${r2(b.ly)}"/>` +
      `<circle class="t-dot" r="3"/>` +
      `<rect class="t-pill" x="${r2(b.x)}" y="${r2(b.y)}" width="${r2(b.w)}" height="${TAG_H}" rx="7"/>` +
      `<text class="t-text" x="${r2(b.x + b.w / 2)}" y="${r2(b.y + TAG_H / 2)}">${esc(String(p.text))}</text>`;
  },
  bounds(p) {
    const b = tagBox(p);
    return [Math.min(0, b.x), Math.min(0, b.y), Math.max(0, b.x + b.w), Math.max(0, b.y + TAG_H)];
  },
  depth: () => 0,
};

// ---------------------------------------------------------------- text
// Free text. With `face` it lies on that plane (e.g. written on the floor).
const text: Shape = {
  defaults: { text: '', size: 13, face: '', anchor: 'middle', weight: 600 },
  geom: ['text', 'size', 'face', 'anchor', 'weight'],
  layer: 'top',
  enter: 'fade',
  render(p, c) {
    const style = `font-size:${p.size}px;font-weight:${p.weight};text-anchor:${p.anchor}`;
    const tf = p.face ? ` transform="${c.iso.onFace[p.face as 'top'](([0, 0]))}"` : '';
    return `<text class="x-text" style="${style}"${tf}>${esc(String(p.text))}</text>`;
  },
  bounds(p) {
    const w = textWidth(String(p.text), `${p.weight} ${p.size}px Inter, system-ui, sans-serif`);
    const x0 = p.anchor === 'start' ? 0 : p.anchor === 'end' ? -w : -w / 2;
    return [x0, -p.size * 0.7, x0 + w, p.size * 0.7];
  },
  depth: () => 0,
};

// ---------------------------------------------------------------- glow
// A pulsing ring on the floor that marks "look here".
const glow: Shape = {
  defaults: { w: 30, d: 30, r: 8, pad: 6 },
  geom: ['w', 'd', 'r', 'pad'],
  layer: 'floor',
  enter: 'fade',
  render(p, c) {
    const foot = roundedFootprint(p.w + p.pad * 2, p.d + p.pad * 2, p.r).map(([x, y]) => [x - p.pad, y - p.pad] as [number, number]);
    const d = pathOf(lift(c.iso, foot, 0));
    return `<path class="g-fill" d="${d}"/><path class="g-ring" d="${d}"/>`;
  },
  bounds(p, c) {
    const foot = roundedFootprint(p.w + p.pad * 2, p.d + p.pad * 2, 0).map(([x, y]) => [x - p.pad, y - p.pad] as [number, number]);
    return boxOf(lift(c.iso, foot, 0));
  },
  depth: (p) => p.x + p.y,
};

export const shapes: Record<string, Shape> = { block, slab, cylinder, sphere, arrow, tag, text, glow };

export type ShapeName = keyof typeof shapes;
