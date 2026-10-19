// Concept graph renderer, ported from the prototype's graph.js.
//
// A layered DAG drawing, not a force cloud: rank comes from prerequisite depth, order
// inside each rank from barycentre sweeps that cut edge crossings, and a median pass
// straightens long chains. The same course always draws the same map. Unit (here: the
// video that teaches the concept) is a SHAPE as well as a colour, importance is node
// SIZE, an enforced link is a solid line and a soft link is dashed.
//
// Two changes for real playlists, which are far larger than the prototype's 31 concepts:
// a wide rank wraps onto several rows of at most ROW_MAX nodes (10), and concepts with no
// link at all are laid out in a block below the graph, shown only on request.
import type { GraphEdge } from "../api";
import { type CourseMap, type MapConcept, unitHex } from "./model";

const SHAPES = ["circle", "square", "diamond", "triangle", "hexagon", "pentagon"] as const;
type Shape = (typeof SHAPES)[number];
const ROW_MAX = 10;               // a wider row would shrink the fitted map below label size
const reduceMotion = typeof matchMedia !== "undefined" && matchMedia("(prefers-reduced-motion: reduce)").matches;

export function shapeOf(unit: number): Shape {
  return unit > 0 ? SHAPES[(unit - 1) % SHAPES.length] : "circle";
}

function shapePath(ctx: CanvasRenderingContext2D, shape: Shape, x: number, y: number, r: number) {
  ctx.beginPath();
  switch (shape) {
    case "square":
      ctx.rect(x - r * 0.86, y - r * 0.86, r * 1.72, r * 1.72);
      break;
    case "diamond":
      ctx.moveTo(x, y - r * 1.2); ctx.lineTo(x + r * 1.2, y);
      ctx.lineTo(x, y + r * 1.2); ctx.lineTo(x - r * 1.2, y);
      ctx.closePath();
      break;
    case "triangle":
      ctx.moveTo(x, y - r * 1.24);
      ctx.lineTo(x + r * 1.1, y + r * 0.8);
      ctx.lineTo(x - r * 1.1, y + r * 0.8);
      ctx.closePath();
      break;
    case "hexagon":
    case "pentagon": {
      const n = shape === "hexagon" ? 6 : 5;
      for (let i = 0; i < n; i++) {
        const a = (Math.PI * 2 * i) / n - Math.PI / 2;
        if (i) ctx.lineTo(x + Math.cos(a) * r * 1.14, y + Math.sin(a) * r * 1.14);
        else ctx.moveTo(x + Math.cos(a) * r * 1.14, y + Math.sin(a) * r * 1.14);
      }
      ctx.closePath();
      break;
    }
    default:
      ctx.arc(x, y, r, 0, Math.PI * 2);
  }
}

const FONT = '"Manrope", system-ui, sans-serif';
const easeOut = (t: number) => 1 - Math.pow(1 - t, 3);

/** Shorten a label until it fits the width the layout can spare. */
function fitLabel(ctx: CanvasRenderingContext2D, text: string, maxW: number) {
  if (ctx.measureText(text).width <= maxW) return text;
  let lo = 1, hi = text.length, best = "";
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    const candidate = text.slice(0, mid).trim() + "…";
    if (ctx.measureText(candidate).width <= maxW) { best = candidate; lo = mid + 1; } else hi = mid - 1;
  }
  return best;
}

interface Node {
  k: MapConcept;
  x0: number; y0: number; x: number; y: number; tx: number; ty: number;
  r: number; shape: Shape; hex: string;
  visible: boolean; dim: boolean; pinned: boolean;
  order: number; bc: number; slot: number; labelDy: number;
}

interface Edge { from: Node; to: Node; link: GraphEdge }

export interface GraphOptions {
  onSelect?: (k: MapConcept) => void;
  onFilter?: (shown: number) => void;
  onEscape?: () => void;
}

export class GraphCanvas {
  showSoft = true;
  showUnlinked = false;
  autoFit = true;
  selected: Node | null = null;
  focusIndex = -1;
  private ctx: CanvasRenderingContext2D;
  private nodes: Node[];
  private index: Record<string, Node> = {};
  private edges: Edge[] = [];
  private filter = { unit: 0, query: "" };
  private hover: Node | null = null;
  private zoom = 1;
  private cam = { x: 0, y: 0 };
  private settle = reduceMotion ? 1 : 0;
  private alive = true;
  private drag: { px: number; py: number; node: Node | null; moved: boolean } | null = null;
  private w = 1;
  private h = 1;
  private unlinkedTop = 0;
  private ro?: ResizeObserver;
  private cleanup: (() => void)[] = [];

  constructor(private canvas: HTMLCanvasElement, private map: CourseMap, private opts: GraphOptions = {}) {
    this.ctx = canvas.getContext("2d")!;
    const src = map.concepts;
    this.nodes = src.map((k, i) => {
      const ang = (i / src.length) * Math.PI * 2;
      return {
        k, x0: Math.cos(ang) * 150, y0: Math.sin(ang) * 110, x: 0, y: 0, tx: 0, ty: 0,
        r: 6 + Math.sqrt(k.dependents.length + 1) * 2.6,
        shape: shapeOf(k.unit), hex: unitHex(k.unit),
        visible: true, dim: false, pinned: false, order: 0, bc: 0, slot: 0, labelDy: 0,
      };
    });
    this.nodes.forEach((n) => (this.index[n.k.id] = n));
    for (const n of this.nodes) {
      for (const p of n.k.prereqs) {
        const from = this.index[p], link = map.edgeBetween(p, n.k.id);
        if (from && link) this.edges.push({ from, to: n, link });
      }
    }
    this.layout();
    this.applyFilter();
    this.resize();
    this.bind();
    if (reduceMotion) this.nodes.forEach((n) => { n.x = n.tx; n.y = n.ty; });
    this.fit();
    this.loop();
  }

  /* ---- Layered layout ---- */
  private layout() {
    const rowGap = 38, colGap = 170;
    const linked = this.nodes.filter((n) => n.k.linked);
    const layers: Node[][] = [];
    for (const n of linked) (layers[n.k.depth] ??= []).push(n);
    for (let i = 0; i < layers.length; i++) layers[i] ??= [];

    // stable seed order, so the drawing is reproducible
    for (const L of layers) {
      L.sort((a, b) => a.k.unit - b.k.unit || (a.k.id < b.k.id ? -1 : 1));
      L.forEach((n, j) => (n.order = j));
    }
    // barycentre sweeps to cut edge crossings
    const bary = (node: Node, up: boolean) => {
      const ids = up ? node.k.prereqs : node.k.dependents;
      let sum = 0, count = 0;
      for (const id of ids) {
        const o = this.index[id];
        if (o) { sum += o.order; count++; }
      }
      return count ? sum / count : node.order;
    };
    for (let pass = 0; pass < 8; pass++) {
      const down = pass % 2 === 0;
      const seq = down ? range(1, layers.length) : range(layers.length - 2, -1);
      for (const li of seq) {
        const L = layers[li];
        L.forEach((n) => (n.bc = bary(n, down)));
        L.sort((a, b) => a.bc - b.bc || a.order - b.order);
        L.forEach((n, j) => (n.order = j));
      }
    }
    // a wide rank wraps onto rows of at most ROW_MAX; ranks still run down the page
    const rows: Node[][] = [];
    for (const L of layers) {
      if (!L.length) continue;
      for (let i = 0; i < L.length; i += ROW_MAX) rows.push(L.slice(i, i + ROW_MAX));
    }
    // rows of one rank sit close together; a new rank starts a little further down
    let y = 0;
    rows.forEach((R, ri) => {
      if (ri > 0) y += R[0].k.depth === rows[ri - 1][0].k.depth ? rowGap : rowGap * 1.6;
      R.forEach((n, j) => { n.ty = y; n.tx = (j - (R.length - 1) / 2) * colGap; });
    });
    // median straightening, inside each row
    const minSep = colGap * 0.62;
    for (let it = 0; it < 6; it++) {
      for (const R of rows) {
        for (const n of R) {
          let acc = 0, c = 0;
          for (const id of [...n.k.prereqs, ...n.k.dependents]) {
            const o = this.index[id];
            if (o) { acc += o.tx; c++; }
          }
          if (c) n.tx += (acc / c - n.tx) * 0.34;
        }
        R.sort((a, b) => a.tx - b.tx);
        for (let j = 1; j < R.length; j++) if (R[j].tx - R[j - 1].tx < minSep) R[j].tx = R[j - 1].tx + minSep;
        for (let j = R.length - 2; j >= 0; j--) if (R[j + 1].tx - R[j].tx < minSep) R[j].tx = R[j + 1].tx - minSep;
      }
    }
    // recentre on the origin
    if (linked.length) {
      const xs = linked.map((n) => n.tx);
      const mid = (Math.min(...xs) + Math.max(...xs)) / 2;
      linked.forEach((n) => (n.tx -= mid));
    }
    // label budget: each node learns how much horizontal room it has
    for (const R of rows) {
      R.sort((a, b) => a.tx - b.tx);
      R.forEach((n, j) => {
        const left = j > 0 ? n.tx - R[j - 1].tx : Infinity;
        const right = j < R.length - 1 ? R[j + 1].tx - n.tx : Infinity;
        const room = Math.min(left, right);
        n.slot = room === Infinity ? colGap * 1.6 : room;
        n.labelDy = (j % 2) * 11;
      });
    }
    // concepts with no link: a block below the graph, in playlist order
    const unlinked = this.nodes.filter((n) => !n.k.linked)
      .sort((a, b) => (a.k.unit || 999) - (b.k.unit || 999) || a.k.label.localeCompare(b.k.label));
    const bottom = linked.length ? Math.max(...linked.map((n) => n.ty)) : 0;
    this.unlinkedTop = bottom + rowGap * 2.6;
    unlinked.forEach((n, i) => {
      const row = Math.floor(i / ROW_MAX), col = i % ROW_MAX;
      const inRow = Math.min(ROW_MAX, unlinked.length - row * ROW_MAX);
      n.tx = (col - (inRow - 1) / 2) * colGap;
      n.ty = this.unlinkedTop + rowGap * 1.2 + row * rowGap * 1.3;
      n.slot = colGap;
      n.labelDy = (col % 2) * 11;
    });
  }

  resize() {
    const rect = this.canvas.getBoundingClientRect();
    const dpr = Math.min(devicePixelRatio || 1, 2);
    this.w = Math.max(rect.width, 1);
    this.h = Math.max(rect.height, 1);
    this.canvas.width = Math.round(this.w * dpr);
    this.canvas.height = Math.round(this.h * dpr);
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    if (this.autoFit) this.fit();
  }

  /** Fit the visible part of the drawing between the floating controls and footer. */
  fit() {
    const shown = this.nodes.filter((n) => n.visible);
    const pool = shown.length ? shown : this.nodes;
    let minX = 1e9, maxX = -1e9, minY = 1e9, maxY = -1e9;
    for (const n of pool) {
      minX = Math.min(minX, n.tx); maxX = Math.max(maxX, n.tx);
      minY = Math.min(minY, n.ty); maxY = Math.max(maxY, n.ty);
    }
    const padX = 92, padY = 56, insetTop = 60, insetBottom = 54;
    const usableH = Math.max(this.h - insetTop - insetBottom, 80);
    const zx = this.w / Math.max(maxX - minX + padX * 2, 1);
    const zy = usableH / Math.max(maxY - minY + padY * 2, 1);
    this.zoom = Math.max(0.12, Math.min(zx, zy, 1.6));
    this.cam.x = (minX + maxX) / 2;
    this.cam.y = (minY + maxY) / 2 - (insetTop - insetBottom) / 2 / this.zoom;
  }

  private toScreen(p: { x: number; y: number }) {
    return { x: (p.x - this.cam.x) * this.zoom + this.w / 2, y: (p.y - this.cam.y) * this.zoom + this.h / 2 };
  }

  /* ---- Filtering ---- */
  applyFilter(patch: Partial<{ unit: number; query: string }> = {}) {
    Object.assign(this.filter, patch);
    const q = this.filter.query.trim().toLowerCase();
    let hits = 0;
    for (const n of this.nodes) {
      const ok = (!this.filter.unit || n.k.unit === this.filter.unit) && (n.k.linked || this.showUnlinked);
      n.visible = ok;
      n.dim = ok && !!q && !n.k.label.toLowerCase().includes(q) && !n.k.aliases.some((a) => a.toLowerCase().includes(q));
      if (ok && !n.dim) hits++;
    }
    this.opts.onFilter?.(hits);
  }

  setShowUnlinked(on: boolean) {
    this.showUnlinked = on;
    this.applyFilter();
    this.autoFit = true;
    this.fit();
  }

  /* ---- Paint ---- */
  private draw() {
    const ctx = this.ctx, ease = this.settle;
    ctx.clearRect(0, 0, this.w, this.h);
    const focus = this.focusIndex >= 0 ? this.nodes[this.focusIndex] : null;
    const active = this.selected || this.hover || focus;
    let related: Record<string, boolean> | null = null;
    if (active) {
      related = { [active.k.id]: true };
      active.k.prereqs.forEach((p) => (related![p] = true));
      active.k.dependents.forEach((p) => (related![p] = true));
    }

    // far out, unit names replace concept names
    if (this.zoom < 0.42) {
      const groups: Record<number, { x: number; y: number; c: number }> = {};
      for (const n of this.nodes) {
        if (!n.visible || !n.k.unit) continue;
        const g = (groups[n.k.unit] ??= { x: 0, y: 0, c: 0 });
        g.x += n.x; g.y += n.y; g.c++;
      }
      ctx.textAlign = "center";
      ctx.font = `700 12px ${FONT}`;
      ctx.fillStyle = "rgba(233,241,243,.4)";
      for (const [id, g] of Object.entries(groups)) {
        const p = this.toScreen({ x: g.x / g.c, y: g.y / g.c });
        const unit = this.map.units[+id - 1];
        ctx.fillText(`Video ${id}${unit ? ": " + fitLabel(ctx, unit.title, 220) : ""}`, p.x, p.y - 30);
      }
    }

    if (this.showUnlinked && this.nodes.some((n) => !n.k.linked && n.visible)) {
      const p = this.toScreen({ x: 0, y: this.unlinkedTop });
      ctx.globalAlpha = ease * 0.7;
      ctx.textAlign = "center";
      ctx.textBaseline = "alphabetic";
      ctx.font = `700 ${Math.max(10, 12 * Math.min(1, this.zoom * 1.4)).toFixed(1)}px ${FONT}`;
      ctx.fillStyle = "#a7bdc5";
      ctx.fillText("Not linked to any other concept", p.x, p.y);
    }

    // edges: direction is drawn, not implied
    ctx.lineCap = "round";
    for (const e of this.edges) {
      if (!e.from.visible || !e.to.visible) continue;
      const soft = e.link.status !== "enforced";
      if (soft && !this.showSoft) continue;
      const a = this.toScreen(e.from), b = this.toScreen(e.to);
      const lit = !!related && related[e.from.k.id] && related[e.to.k.id];
      const dimmed = !!related && !lit;
      ctx.globalAlpha = ease * (dimmed ? 0.07 : lit ? 0.95 : soft ? 0.3 : 0.44);
      ctx.strokeStyle = lit ? "#8fe0da" : "#41606d";
      ctx.lineWidth = lit ? 1.8 : 1;
      if (soft) ctx.setLineDash([4, 4]);
      const mx = (a.x + b.x) / 2, my = (a.y + b.y) / 2;
      ctx.beginPath();
      ctx.moveTo(a.x, a.y);
      ctx.quadraticCurveTo(a.x, my, mx, my);
      ctx.quadraticCurveTo(b.x, my, b.x, b.y);
      ctx.stroke();
      ctx.setLineDash([]);
      // ranks run downward, so an edge always enters its target from above
      if (this.zoom > 0.46) {
        const back = e.to.r * this.zoom + 4, tx = b.x, ty = b.y - back;
        const s = (lit ? 5 : 4) * Math.min(1, Math.max(0.72, this.zoom));
        ctx.globalAlpha = ease * (dimmed ? 0.08 : lit ? 0.95 : 0.5);
        ctx.fillStyle = lit ? "#8fe0da" : "#41606d";
        ctx.beginPath();
        ctx.moveTo(tx, ty + s * 0.9);
        ctx.lineTo(tx - s * 0.78, ty - s * 0.5);
        ctx.lineTo(tx + s * 0.78, ty - s * 0.5);
        ctx.closePath();
        ctx.fill();
      }
    }

    // nodes, then labels: a node drawn later never covers an earlier node's name
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    const labels: { text: string; x: number; y: number; active: boolean; alpha: number; budget: number }[] = [];
    for (const n of this.nodes) {
      if (!n.visible) continue;
      const p = this.toScreen(n);
      const r = Math.max(n.r * this.zoom * (0.5 + ease * 0.5), 2.4);
      const lit = !related || related[n.k.id];
      const isActive = active === n;
      ctx.globalAlpha = ease * (n.dim ? 0.14 : lit ? 1 : 0.18);
      shapePath(ctx, n.shape, p.x, p.y, r);
      if (n.k.taught) {
        ctx.fillStyle = n.hex;
        ctx.fill();
      } else {
        // used but never taught: an outline, so it reads as missing from the playlist
        ctx.fillStyle = "#0b1013";
        ctx.fill();
        ctx.setLineDash([3, 2]);
        ctx.strokeStyle = n.hex;
        ctx.lineWidth = 1.4;
        ctx.stroke();
        ctx.setLineDash([]);
      }
      if (isActive) {
        shapePath(ctx, n.shape, p.x, p.y, r + 5);
        ctx.strokeStyle = "#e9f1f3";
        ctx.lineWidth = 1.6;
        ctx.stroke();
      }
      if (focus === n) {
        shapePath(ctx, n.shape, p.x, p.y, r + 9);
        ctx.setLineDash([4, 3]);
        ctx.strokeStyle = "#63c7c0";
        ctx.lineWidth = 1.4;
        ctx.stroke();
        ctx.setLineDash([]);
      }
      // level of detail: below half zoom only the hubs keep a name
      const label = this.zoom >= 0.5 || n.k.dependents.length >= 3 ? n.k.label : null;
      if (label) {
        labels.push({
          text: label, x: p.x, y: p.y + r + 5 + n.labelDy, active: isActive,
          alpha: ease * (n.dim ? 0.12 : lit ? (isActive ? 1 : 0.8) : 0.14),
          budget: isActive ? 260 : Math.max(n.slot * this.zoom * 0.94, 42),
        });
      }
    }
    const fs = Math.max(9.5, Math.min(13, 11 * Math.max(this.zoom, 0.85)));
    for (const L of labels) {
      ctx.globalAlpha = L.alpha;
      ctx.font = `${L.active ? "700" : "600"} ${fs.toFixed(1)}px ${FONT}`;
      ctx.fillStyle = L.active ? "#ffffff" : "#c2d6db";
      ctx.fillText(fitLabel(ctx, L.text, L.budget), L.x, L.y);
    }
    ctx.globalAlpha = 1;
  }

  private loop() {
    const start = performance.now(), DUR = 1500;
    const frame = (now: number) => {
      if (!this.alive) return;
      if (this.settle < 1) {
        const t = Math.min((now - start) / DUR, 1);
        this.settle = t;
        const e = easeOut(t);
        for (const n of this.nodes) {
          if (n.pinned) continue;
          n.x = n.x0 + (n.tx - n.x0) * e;
          n.y = n.y0 + (n.ty - n.y0) * e;
        }
      }
      this.draw();
      requestAnimationFrame(frame);
    };
    requestAnimationFrame(frame);
  }

  destroy() {
    this.alive = false;
    this.ro?.disconnect();
    this.cleanup.forEach((f) => f());
  }

  /* ---- Hit testing and input ---- */
  private at(cx: number, cy: number): Node | null {
    let best: Node | null = null, bestD = 24;
    for (const n of this.nodes) {
      if (!n.visible || n.dim) continue;
      const p = this.toScreen(n);
      const d = Math.hypot(p.x - cx, p.y - cy);
      if (d < Math.max(n.r * this.zoom + 8, 11) && d < bestD) { best = n; bestD = d; }
    }
    return best;
  }

  private select(node: Node) {
    this.selected = node;
    this.opts.onSelect?.(node.k);
  }

  focusById(id: string) {
    const n = this.index[id];
    if (!n) return;
    if (!n.visible && !n.k.linked) this.setShowUnlinked(true);
    this.focusIndex = this.nodes.indexOf(n);
    this.autoFit = false;
    this.cam.x = n.tx; this.cam.y = n.ty;
    this.zoom = Math.max(this.zoom, 1.1);
    this.select(n);
  }

  zoomBy(factor: number, ox?: number, oy?: number) {
    const before = this.zoom;
    this.zoom = Math.max(0.12, Math.min(3.4, this.zoom * factor));
    this.autoFit = false;
    if (ox !== undefined && oy !== undefined) {
      const k = 1 / before - 1 / this.zoom;
      this.cam.x += (ox - this.w / 2) * k;
      this.cam.y += (oy - this.h / 2) * k;
    }
  }

  private bind() {
    const cv = this.canvas;
    this.ro = new ResizeObserver(() => this.resize());
    this.ro.observe(cv);
    const local = (e: PointerEvent | WheelEvent) => {
      const rect = cv.getBoundingClientRect();
      return { cx: e.clientX - rect.left, cy: e.clientY - rect.top };
    };
    const move = (e: PointerEvent) => {
      const { cx, cy } = local(e);
      if (this.drag) {
        this.autoFit = false;
        if (this.drag.node) {
          this.drag.node.pinned = true;
          this.drag.node.x = (cx - this.w / 2) / this.zoom + this.cam.x;
          this.drag.node.y = (cy - this.h / 2) / this.zoom + this.cam.y;
        } else {
          this.cam.x -= (cx - this.drag.px) / this.zoom;
          this.cam.y -= (cy - this.drag.py) / this.zoom;
        }
        this.drag.px = cx; this.drag.py = cy; this.drag.moved = true;
        return;
      }
      const hit = this.at(cx, cy);
      if (hit !== this.hover) { this.hover = hit; cv.style.cursor = hit ? "pointer" : "grab"; }
    };
    const down = (e: PointerEvent) => {
      const { cx, cy } = local(e);
      cv.setPointerCapture(e.pointerId);
      this.drag = { px: cx, py: cy, node: this.at(cx, cy), moved: false };
    };
    const up = (e: PointerEvent) => {
      if (this.drag && !this.drag.moved && this.drag.node) {
        this.focusIndex = this.nodes.indexOf(this.drag.node);
        this.select(this.drag.node);
      }
      this.drag = null;
      try { cv.releasePointerCapture(e.pointerId); } catch { /* already released */ }
    };
    const cancel = () => (this.drag = null);
    const wheel = (e: WheelEvent) => {
      e.preventDefault();
      const { cx, cy } = local(e);
      this.zoomBy(e.deltaY < 0 ? 1.12 : 0.89, cx, cy);
    };
    // keyboard: Tab steps through concepts, Enter opens the drawer, Escape closes it
    const key = (e: KeyboardEvent) => {
      const order = this.nodes.filter((n) => n.visible && !n.dim);
      if (!order.length) return;
      if (e.key === "Tab") {
        e.preventDefault();
        let i = order.indexOf(this.nodes[this.focusIndex]);
        i = e.shiftKey ? (i <= 0 ? order.length - 1 : i - 1) : (i + 1) % order.length;
        const next = order[i];
        this.focusIndex = this.nodes.indexOf(next);
        this.autoFit = false;
        this.cam.x = next.x; this.cam.y = next.y;
        return;
      }
      if ((e.key === "Enter" || e.key === " ") && this.focusIndex >= 0) {
        e.preventDefault();
        this.select(this.nodes[this.focusIndex]);
        return;
      }
      if (e.key === "Escape") { this.opts.onEscape?.(); return; }
      if (e.key === "+" || e.key === "=") { e.preventDefault(); this.zoomBy(1.18); }
      if (e.key === "-" || e.key === "_") { e.preventDefault(); this.zoomBy(0.85); }
    };
    cv.addEventListener("pointermove", move);
    cv.addEventListener("pointerdown", down);
    cv.addEventListener("pointerup", up);
    cv.addEventListener("pointercancel", cancel);
    cv.addEventListener("wheel", wheel, { passive: false });
    cv.addEventListener("keydown", key);
    this.cleanup.push(() => {
      cv.removeEventListener("pointermove", move);
      cv.removeEventListener("pointerdown", down);
      cv.removeEventListener("pointerup", up);
      cv.removeEventListener("pointercancel", cancel);
      cv.removeEventListener("wheel", wheel);
      cv.removeEventListener("keydown", key);
    });
  }
}

function range(a: number, b: number) {
  const out: number[] = [], step = a < b ? 1 : -1;
  for (let v = a; v !== b; v += step) out.push(v);
  return out;
}
