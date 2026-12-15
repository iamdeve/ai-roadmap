// Isometric projection and geometry helpers.
//
// World axes: x runs to the screen's lower right, y to the lower left, z up.
// Everything is projected with one linear function, so a shape can be drawn
// at the origin and moved with a plain SVG translate.

export type V2 = [number, number];
export type V3 = [number, number, number];

export const r2 = (n: number) => Math.round(n * 100) / 100;

export function pathOf(points: V2[], close = true): string {
  if (points.length === 0) return '';
  return 'M' + points.map(([x, y]) => `${r2(x)} ${r2(y)}`).join('L') + (close ? 'Z' : '');
}

export interface Iso {
  angle: number;
  /** cos(angle): screen x per world unit. */
  cx: number;
  /** sin(angle): screen y per world unit. */
  sy: number;
  project(x: number, y: number, z?: number): V2;
  /** SVG transforms that lay 2D content (text, icons) flat on a face. */
  onFace: {
    top(at: V2): string;
    left(at: V2): string;
    right(at: V2): string;
  };
}

/** 26.565° is the classic 2:1 isometric angle. */
export function createIso(angle = 26.565): Iso {
  const a = (angle * Math.PI) / 180;
  const cx = Math.cos(a);
  const sy = Math.sin(a);
  const project = (x: number, y: number, z = 0): V2 => [(x - y) * cx, (x + y) * sy - z];
  const m = (a1: number, b: number, c: number, d: number, [e, f]: V2) =>
    `matrix(${r2(a1)} ${r2(b)} ${r2(c)} ${r2(d)} ${r2(e)} ${r2(f)})`;
  return {
    angle,
    cx,
    sy,
    project,
    onFace: {
      top: (at) => m(cx, -sy, cx, sy, at),
      left: (at) => m(cx, sy, 0, 1, at),
      right: (at) => m(cx, -sy, 0, 1, at),
    },
  };
}

/** A box's visible faces, drawn with its back-left-bottom corner at the origin. */
export function prismFaces(iso: Iso, w: number, d: number, h: number) {
  const P = iso.project;
  return {
    top: [P(0, 0, h), P(w, 0, h), P(w, d, h), P(0, d, h)] as V2[],
    left: [P(0, d, 0), P(w, d, 0), P(w, d, h), P(0, d, h)] as V2[],
    right: [P(w, 0, 0), P(w, d, 0), P(w, d, h), P(w, 0, h)] as V2[],
    center: {
      top: P(w / 2, d / 2, h),
      left: P(w / 2, d, h / 2),
      right: P(w, d / 2, h / 2),
    },
  };
}

/** Rounded-rectangle footprint in world units, clockwise. */
export function roundedFootprint(w: number, d: number, r = 0, seg = 6): [number, number][] {
  const rr = Math.max(0, Math.min(r, w / 2, d / 2));
  if (rr === 0) return [[0, 0], [w, 0], [w, d], [0, d]];
  const corners: [number, number, number][] = [
    [w - rr, rr, -90],
    [w - rr, d - rr, 0],
    [rr, d - rr, 90],
    [rr, rr, 180],
  ];
  const pts: [number, number][] = [];
  for (const [cx, cy, start] of corners) {
    for (let i = 0; i <= seg; i += 1) {
      const t = ((start + (90 * i) / seg) * Math.PI) / 180;
      pts.push([cx + rr * Math.cos(t), cy + rr * Math.sin(t)]);
    }
  }
  return pts;
}

/** Circle footprint centred on (r, r). */
export function circleFootprint(r: number, seg = 40): [number, number][] {
  const pts: [number, number][] = [];
  for (let i = 0; i < seg; i += 1) {
    const t = (i / seg) * Math.PI * 2;
    pts.push([r + r * Math.cos(t), r + r * Math.sin(t)]);
  }
  return pts;
}

export function lift(iso: Iso, pts: [number, number][], z: number): V2[] {
  return pts.map(([x, y]) => iso.project(x, y, z));
}

/** Convex hull (monotone chain); used for the side silhouette of slabs and cylinders. */
export function hull(points: V2[]): V2[] {
  const p = [...points].sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  if (p.length < 3) return p;
  const cross = (o: V2, a: V2, b: V2) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lower: V2[] = [];
  for (const q of p) {
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], q) <= 0) lower.pop();
    lower.push(q);
  }
  const upper: V2[] = [];
  for (let i = p.length - 1; i >= 0; i -= 1) {
    const q = p[i];
    while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], q) <= 0) upper.pop();
    upper.push(q);
  }
  upper.pop();
  lower.pop();
  return lower.concat(upper);
}

export type Box = [number, number, number, number]; // minX, minY, maxX, maxY

export function boxOf(points: V2[]): Box {
  let a = Infinity, b = Infinity, c = -Infinity, d = -Infinity;
  for (const [x, y] of points) {
    if (x < a) a = x;
    if (y < b) b = y;
    if (x > c) c = x;
    if (y > d) d = y;
  }
  return [a, b, c, d];
}

export function unionBox(boxes: Box[]): Box | null {
  if (boxes.length === 0) return null;
  return boxes.reduce((u, b) => [Math.min(u[0], b[0]), Math.min(u[1], b[1]), Math.max(u[2], b[2]), Math.max(u[3], b[3])]);
}
