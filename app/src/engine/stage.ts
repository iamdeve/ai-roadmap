// The stage: one SVG that shows a scene and animates between states.
//
// A lesson never moves things by hand. Each step describes the whole scene
// ("these actors, with these props"), and `show()` works out the change:
// new actors enter, changed ones tween, missing ones leave. The camera
// follows the content, and flows send beads along 3D routes.

import { type EaseName, clamp01, ease, lerp } from './ease';
import { type Box, type Iso, type V2, type V3, createIso, pathOf, r2, unionBox } from './iso';
import { type Layer, type Props, type RenderCtx, type Shape, shapes } from './shapes';

const NS = 'http://www.w3.org/2000/svg';
const COMMON: Props = { x: 0, y: 0, z: 0, o: 1, s: 1, tone: 'base', ground: 0 };
const META = new Set(['shape', 'enter', 'delay', 'dur', 'ease', 'layer', 'order']);

export type Enter = 'fade' | 'drop' | 'grow' | 'pop' | 'none';

export interface ActorSpec extends Props {
  shape: string;
  enter?: Enter;
  /** ms before this actor starts moving in this step. */
  delay?: number;
  dur?: number;
  ease?: EaseName;
  layer?: Layer;
  /** Overrides painter's order inside the layer. */
  order?: number;
}

export interface FlowSpec {
  route: V3[];
  /** Beads per second. */
  rate?: number;
  /** Screen units per second. */
  speed?: number;
  size?: number;
  tone?: string;
  delay?: number;
  /** Show the route as a faint dotted line. */
  path?: boolean;
  /** Small pop where a bead arrives. */
  burst?: boolean;
}

export interface SceneState {
  actors: Record<string, ActorSpec>;
  flows?: FlowSpec[];
  /** Screen box to frame, or 'auto' (default) to frame every actor. */
  camera?: Box | 'auto';
}

export interface StageOptions {
  angle?: number;
  /** World units per floor grid cell. */
  grid?: number;
  /** Space around the content when the camera frames it. */
  pad?: number;
  /** Smallest view width, so a tiny scene is not blown up. */
  minWidth?: number;
  label?: string;
}

interface Tween {
  from: Props;
  to: Props;
  start: number;
  dur: number;
  ease: (t: number) => number;
  begun: boolean;
}

interface Actor {
  id: string;
  shapeName: string;
  shape: Shape;
  layer: Layer;
  order?: number;
  el: SVGGElement;
  shadow: SVGElement | null;
  cur: Props;
  drawn: Props;
  pivot: V2;
  tw: Tween | null;
  leaving: boolean;
}

interface Flow {
  pts: V2[];
  lens: number[];
  total: number;
  rate: number;
  speed: number;
  size: number;
  tone: string;
  start: number;
  due: number;
  burst: boolean;
  live: boolean;
  guide: SVGPathElement | null;
}

interface Bead { flow: Flow; el: SVGCircleElement; d: number }

let stageCount = 0;

export interface Stage {
  iso: Iso;
  svg: SVGSVGElement;
  show(state: SceneState, opts?: { dur?: number; instant?: boolean }): void;
  has(id: string): boolean;
  destroy(): void;
}

export function createStage(host: HTMLElement, opts: StageOptions = {}): Stage {
  const iso = createIso(opts.angle);
  const uid = `st${(stageCount += 1)}`;
  const ctx: RenderCtx = { iso, ref: (n) => `url(#${uid}-${n})` };
  const reduce = typeof matchMedia === 'function' ? matchMedia('(prefers-reduced-motion: reduce)') : null;
  const pad = opts.pad ?? 30;
  const minWidth = opts.minWidth ?? 500;

  const svg = document.createElementNS(NS, 'svg');
  svg.setAttribute('class', 'stage');
  svg.setAttribute('role', 'img');
  svg.setAttribute('aria-label', opts.label ?? 'Isometric diagram');
  svg.setAttribute('preserveAspectRatio', 'xMidYMid meet');
  svg.innerHTML = defs(uid, iso, opts.grid ?? 24) +
    `<rect class="stage-floor" x="-6000" y="-6000" width="12000" height="12000" fill="url(#${uid}-grid)"/>`;
  const layers = {} as Record<Layer | 'flows', SVGGElement>;
  for (const name of ['floor', 'under', 'main', 'flows', 'top'] as const) {
    const g = document.createElementNS(NS, 'g');
    g.setAttribute('class', `layer-${name}`);
    svg.append(g);
    layers[name] = g;
  }
  host.append(svg);

  const actors = new Map<string, Actor>();
  let flows: Flow[] = [];
  let beads: Bead[] = [];
  let raf = 0;
  let last = performance.now();
  let orderDirty = true;

  // Camera: `raw` is the content box; the view is that box widened to the host's shape.
  let camRaw: Box = [-200, -120, 200, 120];
  let view: Box = fit(camRaw);
  let camTw: { from: Box; to: Box; start: number; dur: number } | null = null;
  setView(view);

  const ro = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(() => {
    view = fit(camRaw);
    camTw = null;
    setView(view);
  });
  ro?.observe(host);

  // ------------------------------------------------------------ camera
  function fit(b: Box): Box {
    let [x0, y0, x1, y1] = [b[0] - pad, b[1] - pad, b[2] + pad, b[3] + pad];
    let w = Math.max(x1 - x0, minWidth);
    let h = y1 - y0;
    const cx = (b[0] + b[2]) / 2, cy = (b[1] + b[3]) / 2;
    const rect = host.getBoundingClientRect();
    const aspect = rect.width > 0 && rect.height > 0 ? rect.width / rect.height : 16 / 10;
    if (w / h > aspect) h = w / aspect; else w = h * aspect;
    return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2];
  }

  function setView(b: Box) {
    svg.setAttribute('viewBox', `${r2(b[0])} ${r2(b[1])} ${r2(b[2] - b[0])} ${r2(b[3] - b[1])}`);
  }

  function contentBox(targets: { shape: Shape; p: Props }[]): Box | null {
    return unionBox(targets.map(({ shape, p }) => {
      const [ox, oy] = iso.project(p.x, p.y, p.z);
      const b = shape.bounds(p, ctx);
      return [b[0] + ox, b[1] + oy, b[2] + ox, b[3] + oy] as Box;
    }));
  }

  // ------------------------------------------------------------ actors
  function create(id: string, name: string, shape: Shape, props: Props, layer: Layer, order?: number): Actor {
    const el = document.createElementNS(NS, 'g');
    el.dataset.actor = id;
    layers[layer].append(el);
    const a: Actor = { id, shapeName: name, shape, layer, order, el, shadow: null, cur: { ...props }, drawn: {}, pivot: [0, 0], tw: null, leaving: false };
    actors.set(id, a);
    orderDirty = true;
    paint(a, true);
    return a;
  }

  function geomChanged(a: Actor): boolean {
    for (const k of a.shape.geom) {
      const v = a.cur[k], w = a.drawn[k];
      if (typeof v === 'number' && typeof w === 'number') {
        if (Math.abs(v - w) > 0.01) return true;
      } else if (v !== w) return true;
    }
    return false;
  }

  function paint(a: Actor, force = false) {
    const p = a.cur;
    const cls = `actor shape-${a.shapeName} tone-${p.tone}`;
    if (a.el.getAttribute('class') !== cls) a.el.setAttribute('class', cls);
    if (force || geomChanged(a)) {
      a.el.innerHTML = a.shape.render(p, ctx);
      a.shadow = a.el.querySelector(':scope > .shadow');
      for (const k of a.shape.geom) a.drawn[k] = p[k];
      const b = a.shape.bounds(p, ctx);
      a.pivot = [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2];
    }
    const [tx, ty] = iso.project(p.x, p.y, p.z);
    let t = `translate(${r2(tx)} ${r2(ty)})`;
    if (Math.abs(p.s - 1) > 0.001) {
      const [px, py] = a.pivot;
      t += ` translate(${r2(px)} ${r2(py)}) scale(${r2(Math.max(0.001, p.s))}) translate(${r2(-px)} ${r2(-py)})`;
    }
    a.el.setAttribute('transform', t);
    a.el.style.opacity = p.o >= 0.999 ? '' : String(r2(Math.max(0, p.o)));
    a.el.style.display = p.o <= 0.001 ? 'none' : '';
    if (a.shadow) {
      const lifted = Math.max(0, p.z - (p.ground ?? 0));
      a.shadow.setAttribute('transform', `translate(0 ${r2(lifted)})`);
      a.shadow.style.opacity = String(r2(Math.max(0, 1 - lifted / 140)));
    }
  }

  function sortLayers() {
    orderDirty = false;
    const byLayer = new Map<Layer, Actor[]>();
    for (const a of actors.values()) {
      const list = byLayer.get(a.layer) ?? [];
      list.push(a);
      byLayer.set(a.layer, list);
    }
    for (const [layer, list] of byLayer) {
      list.sort((a, b) => (a.order ?? a.shape.depth(a.cur)) - (b.order ?? b.shape.depth(b.cur)));
      const g = layers[layer];
      const children = g.children;
      let same = children.length === list.length;
      for (let i = 0; same && i < list.length; i += 1) if (children[i] !== list[i].el) same = false;
      if (!same) for (const a of list) g.append(a.el);
    }
  }

  // ------------------------------------------------------------ flows
  function buildFlow(spec: FlowSpec, now: number, still: boolean): Flow {
    const pts = spec.route.map(([x, y, z]) => iso.project(x, y, z));
    const lens = [0];
    for (let i = 1; i < pts.length; i += 1) lens.push(lens[i - 1] + Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]));
    let guide: SVGPathElement | null = null;
    if (spec.path || still) {
      guide = document.createElementNS(NS, 'path');
      guide.setAttribute('class', `flow-path tone-${spec.tone ?? 'accent'}`);
      guide.setAttribute('d', pathOf(pts, false));
      layers.flows.prepend(guide);
    }
    return {
      pts, lens, total: lens[lens.length - 1],
      rate: spec.rate ?? 1.4, speed: spec.speed ?? 120, size: spec.size ?? 4,
      tone: spec.tone ?? 'accent', start: now + (spec.delay ?? 0), due: 0.999,
      burst: spec.burst ?? true, live: !still, guide,
    };
  }

  function pointAt(f: Flow, d: number): V2 {
    if (f.total === 0) return f.pts[f.pts.length - 1];
    let i = 1;
    while (i < f.pts.length - 1 && f.lens[i] < d) i += 1;
    const seg = f.lens[i] - f.lens[i - 1] || 1;
    const t = clamp01((d - f.lens[i - 1]) / seg);
    return [lerp(f.pts[i - 1][0], f.pts[i][0], t), lerp(f.pts[i - 1][1], f.pts[i][1], t)];
  }

  function burst([x, y]: V2, tone: string) {
    const c = document.createElementNS(NS, 'circle');
    c.setAttribute('class', `bead-pop tone-${tone}`);
    c.setAttribute('cx', String(r2(x)));
    c.setAttribute('cy', String(r2(y)));
    c.setAttribute('r', '5');
    layers.flows.append(c);
    setTimeout(() => c.remove(), 520);
  }

  function stepFlows(now: number, dt: number): boolean {
    for (const f of flows) {
      if (!f.live || now < f.start) continue;
      f.due += dt * f.rate;
      while (f.due >= 1) {
        f.due -= 1;
        const el = document.createElementNS(NS, 'circle');
        el.setAttribute('class', `bead tone-${f.tone}`);
        el.setAttribute('r', String(f.size));
        layers.flows.append(el);
        beads.push({ flow: f, el, d: 0 });
      }
    }
    beads = beads.filter((b) => {
      b.d += b.flow.speed * dt;
      const at = pointAt(b.flow, b.d);
      if (b.d >= b.flow.total) {
        b.el.remove();
        if (b.flow.burst) burst(at, b.flow.tone);
        return false;
      }
      b.el.setAttribute('transform', `translate(${r2(at[0])} ${r2(at[1])})`);
      b.el.style.opacity = String(r2(Math.min(1, b.d / 12, (b.flow.total - b.d) / 10 + 0.4)));
      return true;
    });
    return flows.some((f) => f.live) || beads.length > 0;
  }

  // ------------------------------------------------------------ loop
  function frame(now: number) {
    raf = 0;
    const dt = Math.min(0.05, Math.max(0, (now - last) / 1000));
    last = now;
    let busy = false;

    for (const a of [...actors.values()]) {
      const tw = a.tw;
      if (!tw) continue;
      if (now < tw.start) { busy = true; continue; }
      if (!tw.begun) {
        tw.begun = true;
        for (const k in tw.to) if (typeof tw.to[k] !== 'number') a.cur[k] = tw.to[k];
      }
      const k = tw.dur > 0 ? clamp01((now - tw.start) / tw.dur) : 1;
      const e = tw.ease(k);
      for (const key in tw.to) {
        const to = tw.to[key];
        if (typeof to !== 'number') continue;
        const from = typeof tw.from[key] === 'number' ? tw.from[key] : to;
        a.cur[key] = k >= 1 ? to : lerp(from, to, e);
      }
      paint(a);
      orderDirty = true;
      if (k >= 1) {
        a.tw = null;
        if (a.leaving) { a.el.remove(); actors.delete(a.id); }
      } else busy = true;
    }

    if (camTw) {
      const k = camTw.dur > 0 ? clamp01((now - camTw.start) / camTw.dur) : 1;
      const e = ease.inOut(k);
      view = camTw.from.map((v, i) => lerp(v, camTw!.to[i], e)) as Box;
      setView(view);
      if (k >= 1) camTw = null; else busy = true;
    }

    if (stepFlows(now, dt)) busy = true;
    if (orderDirty) sortLayers();
    if (busy) kick();
  }

  function kick() {
    if (!raf) {
      last = performance.now();
      raf = requestAnimationFrame(frame);
    }
  }

  // ------------------------------------------------------------ show
  function show(state: SceneState, o: { dur?: number; instant?: boolean } = {}) {
    const now = performance.now();
    const still = !!reduce?.matches || !!o.instant;
    const base = still ? 0 : o.dur ?? 650;
    const seen = new Set<string>();
    const targets: { shape: Shape; p: Props }[] = [];

    for (const [id, spec] of Object.entries(state.actors)) {
      const shape = shapes[spec.shape];
      if (!shape) throw new Error(`Unknown shape "${spec.shape}" for actor "${id}"`);
      seen.add(id);
      const target: Props = { ...COMMON, ...shape.defaults };
      for (const k in spec) if (!META.has(k) && spec[k] !== undefined) target[k] = spec[k];
      targets.push({ shape, p: target });

      const dur = still ? 0 : spec.dur ?? base;
      const delay = still ? 0 : spec.delay ?? 0;
      const layer = spec.layer ?? shape.layer;
      let a = actors.get(id);
      let easeName: EaseName = spec.ease ?? 'inOut';

      if (a && (a.shapeName !== spec.shape || a.layer !== layer)) {
        a.el.remove();
        actors.delete(id);
        a = undefined;
      }
      if (!a) {
        const enter = spec.enter ?? shape.enter;
        const start: Props = { ...target, o: 0 };
        if (enter === 'drop') { start.z = target.z + 60; easeName = spec.ease ?? 'drop'; }
        if (enter === 'grow' && shape.grows) { start[shape.grows] = 0; start.o = 1; easeName = spec.ease ?? 'out'; }
        if (enter === 'pop') { start.s = 0.3; easeName = spec.ease ?? 'back'; }
        if (enter === 'fade') easeName = spec.ease ?? 'out';
        if (enter === 'none') start.o = target.o;
        a = create(id, spec.shape, shape, start, layer, spec.order);
      }
      a.leaving = false;
      a.order = spec.order;
      a.tw = { from: { ...a.cur }, to: target, start: now + delay, dur, ease: ease[easeName], begun: false };
    }

    for (const a of actors.values()) {
      if (seen.has(a.id) || a.leaving) continue;
      a.leaving = true;
      a.tw = { from: { ...a.cur }, to: { ...a.cur, o: 0, s: a.cur.s * 0.92 }, start: now, dur: still ? 0 : 260, ease: ease.in, begun: true };
    }

    // Camera
    const box = state.camera && state.camera !== 'auto' ? state.camera : contentBox(targets);
    if (box) {
      camRaw = box;
      const to = fit(box);
      if (still) { view = to; setView(view); camTw = null; }
      else camTw = { from: view, to, start: now, dur: Math.max(base, 500) };
    }

    // Flows replace the previous step's flows. Beads in flight are cleared too:
    // the camera may reframe, and they would be left floating over nothing.
    for (const f of flows) { f.live = false; f.guide?.remove(); }
    for (const b of beads) b.el.remove();
    beads = [];
    flows = (state.flows ?? []).map((f) => buildFlow(f, now, still));

    kick();
    if (still) frame(now);
  }

  function destroy() {
    if (raf) cancelAnimationFrame(raf);
    ro?.disconnect();
    actors.clear();
    svg.remove();
  }

  return { iso, svg, show, has: (id) => actors.has(id), destroy };
}

function defs(uid: string, iso: Iso, g: number): string {
  const W = 2 * g * iso.cx, H = 2 * g * iso.sy;
  const f = (n: number) => Math.round(n * 1000) / 1000;
  return `<defs>
  <filter id="${uid}-soft" x="-30%" y="-40%" width="160%" height="180%"><feGaussianBlur stdDeviation="2.6"/></filter>
  <pattern id="${uid}-dots" width="5" height="5" patternUnits="userSpaceOnUse"><circle class="p-dot" cx="2.5" cy="2.5" r="1.05"/></pattern>
  <radialGradient id="${uid}-ball" cx="35%" cy="30%" r="70%">
    <stop offset="0" stop-color="#fff" stop-opacity=".75"/><stop offset=".45" stop-color="#fff" stop-opacity=".08"/><stop offset="1" stop-color="#000" stop-opacity=".18"/>
  </radialGradient>
  <linearGradient id="${uid}-shine" x1="0" x2="1" y1="0" y2="0">
    <stop offset="0" stop-color="#000" stop-opacity=".05"/><stop offset=".35" stop-color="#fff" stop-opacity=".22"/><stop offset="1" stop-color="#000" stop-opacity=".16"/>
  </linearGradient>
  <pattern id="${uid}-grid" x="${f(-W / 2)}" y="0" width="${f(W)}" height="${f(H)}" patternUnits="userSpaceOnUse">
    <path class="grid-line" d="M${f(W / 2)} 0L${f(W)} ${f(H / 2)}L${f(W / 2)} ${f(H)}L0 ${f(H / 2)}Z"/>
    <circle class="grid-dot" cx="${f(W / 2)}" cy="0" r="1.3"/><circle class="grid-dot" cx="${f(W / 2)}" cy="${f(H)}" r="1.3"/>
    <circle class="grid-dot" cx="0" cy="${f(H / 2)}" r="1.3"/><circle class="grid-dot" cx="${f(W)}" cy="${f(H / 2)}" r="1.3"/>
  </pattern>
</defs>`;
}
