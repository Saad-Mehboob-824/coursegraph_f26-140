// The course map drawn from the layout the pipeline computed (layout.layered): one
// collapsible group per video, stacked in course order, prerequisite edges running down the
// page. Nothing is laid out here, so the picture is the same in every browser and matches
// what the tests checked; the renderer only draws, filters by view, collapses groups, pans,
// zooms and highlights. Unit stays a SHAPE as well as a colour (as in v1 and the
// prototype), an enforced link is solid, a soft link dashed, a never-taught concept an
// outline, and the concept the player is teaching right now gets a ring.
import type { GraphEdge, Layout, LayoutGroup, LayoutNode } from "../api";
import { type CourseMap, type MapConcept, unitHex } from "./model";

const SHAPES = ["circle", "square", "diamond", "triangle", "hexagon", "pentagon"] as const;
type Shape = (typeof SHAPES)[number];
const FONT = '"Manrope", system-ui, sans-serif';
const HEADER = 38;

export function shapeOf(unit: number): Shape {
  return unit > 0 ? SHAPES[(unit - 1) % SHAPES.length] : "circle";
}

function shapePath(ctx: CanvasRenderingContext2D, shape: Shape, x: number, y: number, r: number) {
  ctx.beginPath();
  switch (shape) {
    case "square": ctx.rect(x - r * 0.86, y - r * 0.86, r * 1.72, r * 1.72); break;
    case "diamond":
      ctx.moveTo(x, y - r * 1.2); ctx.lineTo(x + r * 1.2, y); ctx.lineTo(x, y + r * 1.2); ctx.lineTo(x - r * 1.2, y);
      ctx.closePath(); break;
    case "triangle":
      ctx.moveTo(x, y - r * 1.24); ctx.lineTo(x + r * 1.1, y + r * 0.8); ctx.lineTo(x - r * 1.1, y + r * 0.8);
      ctx.closePath(); break;
    case "hexagon":
    case "pentagon": {
      const n = shape === "hexagon" ? 6 : 5;
      for (let i = 0; i < n; i++) {
        const a = (Math.PI * 2 * i) / n - Math.PI / 2;
        if (i) ctx.lineTo(x + Math.cos(a) * r * 1.14, y + Math.sin(a) * r * 1.14);
        else ctx.moveTo(x + Math.cos(a) * r * 1.14, y + Math.sin(a) * r * 1.14);
      }
      ctx.closePath(); break;
    }
    default: ctx.arc(x, y, r, 0, Math.PI * 2);
  }
}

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

function roundRect(ctx: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, r: number) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

interface Node { k: MapConcept; l: LayoutNode; shape: Shape; hex: string; visible: boolean; dim: boolean }
interface Group { g: LayoutGroup; collapsed: boolean; visible: boolean; nodes: Node[] }
interface Edge { from: Node; to: Node; link: GraphEdge }

export interface LayeredOptions {
  onSelect?: (k: MapConcept | null) => void;
  onGroupToggle?: (unit: number, collapsed: boolean) => void;
  onView?: (shown: number) => void;
  ambient?: boolean;            // the player's small map: no hover chrome, lighter labels
}

export class LayeredGraph {
  showSoft = true;
  selected: Node | null = null;
  current: Node | null = null;
  private ctx: CanvasRenderingContext2D;
  private nodes: Node[];
  private index: Record<string, Node> = {};
  private groups: Group[];
  private groupOf: Record<number, Group> = {};
  private edges: Edge[] = [];
  private hover: Node | null = null;
  private hoverGroup: Group | null = null;
  private zoom = 1;
  private cam = { x: 0, y: 0 };
  private w = 1;
  private h = 1;
  private view: string = "all";
  private query = "";
  private alive = true;
  private drag: { px: number; py: number; moved: boolean } | null = null;
  private ro?: ResizeObserver;
  private cleanup: (() => void)[] = [];
  private needsDraw = true;

  constructor(private canvas: HTMLCanvasElement, private layout: Layout, map: CourseMap,
    private opts: LayeredOptions = {}) {
    this.ctx = canvas.getContext("2d")!;
    this.nodes = layout.nodes.filter((l) => map.byId[l.id]).map((l) => {
      const k = map.byId[l.id];
      return { k, l, shape: shapeOf(l.group), hex: unitHex(l.group), visible: true, dim: false };
    });
    this.nodes.forEach((n) => (this.index[n.k.id] = n));
    this.groups = layout.groups.map((g) => ({
      g, collapsed: g.collapsed, visible: true,
      nodes: g.node_ids.map((id) => this.index[id]).filter((n): n is Node => !!n),
    }));
    this.groups.forEach((gr) => (this.groupOf[gr.g.id] = gr));
    for (const e of map.edges) {
      const from = this.index[e.prereq], to = this.index[e.target];
      if (from && to) this.edges.push({ from, to, link: e });
    }
    this.applyView();
    this.resize();
    this.bind();
    this.fit();
    this.loop();
  }

  /* ---- Views, groups and highlights ---- */
  setView(id: string) {
    this.view = this.layout.views.some((v) => v.id === id) ? id : "all";
    this.applyView();
    this.fit();
  }

  viewId() { return this.view; }

  setQuery(q: string) {
    this.query = q.trim().toLowerCase();
    this.applyView();
  }

  private applyView() {
    const view = this.layout.views.find((v) => v.id === this.view) ?? this.layout.views[0];
    const ids = new Set(view ? view.node_ids : this.nodes.map((n) => n.k.id));
    const groups = new Set(view ? view.groups : this.groups.map((g) => g.g.id));
    let shown = 0;
    for (const gr of this.groups) gr.visible = groups.has(gr.g.id);
    for (const n of this.nodes) {
      const gr = this.groupOf[n.l.group];
      n.visible = ids.has(n.k.id) && !!gr && gr.visible && !gr.collapsed;
      n.dim = n.visible && !!this.query && !n.k.label.toLowerCase().includes(this.query)
        && !n.k.aliases.some((a) => a.toLowerCase().includes(this.query));
      if (n.visible && !n.dim) shown++;
    }
    this.opts.onView?.(shown);
    this.needsDraw = true;
  }

  toggleGroup(unit: number, collapsed?: boolean) {
    const gr = this.groupOf[unit];
    if (!gr) return;
    gr.collapsed = collapsed ?? !gr.collapsed;
    this.opts.onGroupToggle?.(unit, gr.collapsed);
    this.applyView();
  }

  collapseAll(collapsed: boolean, except?: number) {
    for (const gr of this.groups) gr.collapsed = gr.g.id === except ? false : collapsed;
    this.applyView();
    this.fit();
  }

  isCollapsed(unit: number) { return !!this.groupOf[unit]?.collapsed; }

  /** The concept being taught right now (the player calls this as the video plays). */
  setCurrent(id: string | null) {
    const n = id ? this.index[id] ?? null : null;
    if (n === this.current) return;
    this.current = n;
    if (n && !n.visible) {
      const gr = this.groupOf[n.l.group];
      if (gr?.collapsed) this.toggleGroup(gr.g.id, false);
    }
    this.needsDraw = true;
  }

  select(id: string | null) {
    this.selected = id ? this.index[id] ?? null : null;
    this.opts.onSelect?.(this.selected?.k ?? null);
    this.needsDraw = true;
  }

  focusById(id: string) {
    const n = this.index[id];
    if (!n) return;
    const gr = this.groupOf[n.l.group];
    if (gr?.collapsed) this.toggleGroup(gr.g.id, false);
    if (!n.visible) this.setView("all");
    this.cam.x = n.l.x; this.cam.y = n.l.y;
    this.zoom = Math.max(this.zoom, 1.1);
    this.select(id);
  }

  /* ---- Geometry ---- */
  resize() {
    const rect = this.canvas.getBoundingClientRect();
    const dpr = Math.min(devicePixelRatio || 1, 2);
    this.w = Math.max(rect.width, 1);
    this.h = Math.max(rect.height, 1);
    this.canvas.width = Math.round(this.w * dpr);
    this.canvas.height = Math.round(this.h * dpr);
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.needsDraw = true;
  }

  private groupBox(gr: Group) {
    const h = gr.collapsed ? HEADER : gr.g.h;
    return { x: gr.g.x, y: gr.g.y, w: gr.g.w, h };
  }

  /** Visible groups keep their layout order but close the gaps collapsed ones leave. */
  private stackedGroups(): { gr: Group; x: number; y: number; w: number; h: number }[] {
    const out = [] as { gr: Group; x: number; y: number; w: number; h: number }[];
    let y = 0;
    const gap = this.layout.params.group_gap ?? 48;
    for (const gr of this.groups) {
      if (!gr.visible) continue;
      const box = this.groupBox(gr);
      out.push({ gr, x: box.x, y, w: box.w, h: box.h });
      y += box.h + gap;
    }
    return out;
  }

  private boxes: { gr: Group; x: number; y: number; w: number; h: number }[] = [];

  fit() {
    this.boxes = this.stackedGroups();
    let minX = 1e9, maxX = -1e9, minY = 1e9, maxY = -1e9;
    const pool = this.boxes.length ? this.boxes : [{ x: 0, y: 0, w: this.layout.width, h: this.layout.height }];
    for (const b of pool) {
      minX = Math.min(minX, b.x); maxX = Math.max(maxX, b.x + b.w);
      minY = Math.min(minY, b.y); maxY = Math.max(maxY, b.y + b.h);
    }
    const padX = 24, padY = 24, insetTop = this.opts.ambient ? 8 : 56, insetBottom = this.opts.ambient ? 8 : 50;
    const usableH = Math.max(this.h - insetTop - insetBottom, 80);
    const zx = this.w / Math.max(maxX - minX + padX * 2, 1);
    const zy = usableH / Math.max(maxY - minY + padY * 2, 1);
    this.zoom = Math.max(0.1, Math.min(zx, zy, 1.4));
    this.cam.x = (minX + maxX) / 2;
    this.cam.y = (minY + maxY) / 2 - (insetTop - insetBottom) / 2 / this.zoom;
    this.needsDraw = true;
  }

  zoomBy(factor: number, ox?: number, oy?: number) {
    const before = this.zoom;
    this.zoom = Math.max(0.1, Math.min(3.2, this.zoom * factor));
    if (ox !== undefined && oy !== undefined) {
      const k = 1 / before - 1 / this.zoom;
      this.cam.x += (ox - this.w / 2) * k;
      this.cam.y += (oy - this.h / 2) * k;
    }
    this.needsDraw = true;
  }

  private toScreen(p: { x: number; y: number }) {
    return { x: (p.x - this.cam.x) * this.zoom + this.w / 2, y: (p.y - this.cam.y) * this.zoom + this.h / 2 };
  }

  private toWorld(cx: number, cy: number) {
    return { x: (cx - this.w / 2) / this.zoom + this.cam.x, y: (cy - this.h / 2) / this.zoom + this.cam.y };
  }

  /* ---- Paint ---- */
  private draw() {
    const ctx = this.ctx;
    ctx.clearRect(0, 0, this.w, this.h);
    this.boxes = this.stackedGroups();
    const active = this.selected || this.hover || this.current;
    let related: Record<string, boolean> | null = null;
    if (active) {
      related = { [active.k.id]: true };
      active.k.prereqs.forEach((p) => (related![p] = true));
      active.k.dependents.forEach((p) => (related![p] = true));
    }
    const ambient = !!this.opts.ambient;
    const z = this.zoom;

    // group boxes
    for (const b of this.boxes) {
      const p = this.toScreen(b), w = b.w * z, h = b.h * z;
      const unit = b.gr.g.id;
      const hex = unit ? unitHex(unit) : "#74909b";
      const isCurrentGroup = !!this.current && this.current.l.group === unit;
      roundRect(ctx, p.x, p.y, w, h, 10 * Math.min(z, 1.2));
      ctx.fillStyle = isCurrentGroup ? "rgba(99,199,192,.07)" : b.gr === this.hoverGroup ? "rgba(255,255,255,.035)" : "rgba(255,255,255,.02)";
      ctx.fill();
      ctx.strokeStyle = isCurrentGroup ? "rgba(99,199,192,.55)" : "rgba(45,67,78,.9)";
      ctx.lineWidth = 1;
      ctx.stroke();
      // header: unit marker, title, count, collapse caret
      const fs = Math.max(9, Math.min(13, 12 * Math.max(z, 0.8)));
      ctx.font = `700 ${fs.toFixed(1)}px ${FONT}`;
      ctx.textBaseline = "middle";
      ctx.textAlign = "left";
      const hy = p.y + Math.min(HEADER * z, 26) / 2 + 2;
      shapePath(ctx, shapeOf(unit), p.x + 14, hy, 5);
      ctx.fillStyle = hex;
      if (unit) ctx.fill(); else { ctx.strokeStyle = hex; ctx.setLineDash([2, 2]); ctx.stroke(); ctx.setLineDash([]); }
      ctx.fillStyle = isCurrentGroup ? "#e9f1f3" : "#a7bdc5";
      const label = unit ? `Video ${unit} · ${b.gr.g.title}` : b.gr.g.title;
      const count = `${b.gr.nodes.length}`;
      ctx.fillText(fitLabel(ctx, label, w - 96), p.x + 26, hy);
      ctx.textAlign = "right";
      ctx.fillStyle = "#74909b";
      ctx.font = `600 ${(fs - 1).toFixed(1)}px ${FONT}`;
      ctx.fillText(`${count} ${b.gr.collapsed ? "▸" : "▾"}`, p.x + w - 12, hy);
    }

    // edges (collapsed groups: aggregate to the header)
    ctx.lineCap = "round";
    const endpoint = (n: Node) => {
      const gr = this.groupOf[n.l.group];
      const box = this.boxes.find((b) => b.gr === gr);
      if (!box) return null;
      if (gr.collapsed) return { x: box.x + box.w / 2, y: box.y + HEADER / 2, hidden: true };
      if (!n.visible) return null;
      return { x: n.l.x, y: box.y + (n.l.y - gr.g.y), hidden: false };
    };
    for (const e of this.edges) {
      const soft = e.link.status !== "enforced";
      if (soft && !this.showSoft) continue;
      const A = endpoint(e.from), B = endpoint(e.to);
      if (!A || !B || (A.hidden && B.hidden)) continue;
      const a = this.toScreen(A), b = this.toScreen(B);
      const lit = !!related && related[e.from.k.id] && related[e.to.k.id];
      const dimmed = !!related && !lit;
      const external = e.link.kind === "external";
      ctx.globalAlpha = dimmed ? 0.06 : lit ? 0.95 : soft ? (ambient ? 0.22 : 0.3) : 0.5;
      ctx.strokeStyle = lit ? "#8fe0da" : external ? "#4e6772" : "#41606d";
      ctx.lineWidth = lit ? 1.8 : external ? 0.9 : 1.1;
      if (soft) ctx.setLineDash([4, 4]);
      const dy = Math.max((b.y - a.y) * 0.5, 18 * z);
      ctx.beginPath();
      ctx.moveTo(a.x, a.y + e.from.l.r * z * 0.6);
      ctx.bezierCurveTo(a.x, a.y + dy, b.x, b.y - dy, b.x, b.y - e.to.l.r * z - 3);
      ctx.stroke();
      ctx.setLineDash([]);
      if (z > 0.45 && !B.hidden) {
        const s = (lit ? 5 : 4) * Math.min(1, Math.max(0.72, z));
        const ty = b.y - e.to.l.r * z - 3;
        ctx.fillStyle = lit ? "#8fe0da" : "#41606d";
        ctx.beginPath();
        ctx.moveTo(b.x, ty + s * 0.9); ctx.lineTo(b.x - s * 0.78, ty - s * 0.6); ctx.lineTo(b.x + s * 0.78, ty - s * 0.6);
        ctx.closePath(); ctx.fill();
      }
    }

    // nodes, then labels
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    const labels: { text: string; x: number; y: number; active: boolean; alpha: number; budget: number }[] = [];
    const gap = this.layout.params.node_gap ?? 160;
    for (const n of this.nodes) {
      if (!n.visible) continue;
      const P = endpoint(n);
      if (!P) continue;
      const p = this.toScreen(P);
      const r = Math.max(n.l.r * z, 2.6);
      const lit = !related || related[n.k.id];
      const isActive = active === n;
      const isCurrent = this.current === n;
      ctx.globalAlpha = n.dim ? 0.14 : lit ? 1 : 0.2;
      if (isCurrent) {
        ctx.beginPath(); ctx.arc(p.x, p.y, r + 9, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(99,199,192,.18)"; ctx.fill();
      }
      shapePath(ctx, n.shape, p.x, p.y, r);
      if (n.k.taught) { ctx.fillStyle = n.hex; ctx.fill(); }
      else {
        ctx.fillStyle = "#0b1013"; ctx.fill();
        ctx.setLineDash([3, 2]); ctx.strokeStyle = n.hex; ctx.lineWidth = 1.4; ctx.stroke(); ctx.setLineDash([]);
      }
      if (isActive || isCurrent) {
        shapePath(ctx, n.shape, p.x, p.y, r + 5);
        ctx.strokeStyle = isCurrent ? "#85dbd5" : "#e9f1f3";
        ctx.lineWidth = isCurrent ? 2 : 1.6;
        ctx.stroke();
      }
      const show = z >= 0.42 || isActive || isCurrent || (n.k.dependents.length >= 3 && z >= 0.25);
      if (show) {
        labels.push({
          text: n.k.label, x: p.x, y: p.y + r + 5, active: isActive || isCurrent,
          alpha: n.dim ? 0.12 : lit ? (isActive || isCurrent ? 1 : ambient ? 0.7 : 0.82) : 0.16,
          budget: isActive || isCurrent ? 240 : Math.max(gap * z * 0.9, 40),
        });
      }
    }
    const fs = Math.max(9.5, Math.min(13, 11 * Math.max(z, 0.85)));
    for (const L of labels) {
      ctx.globalAlpha = L.alpha;
      ctx.font = `${L.active ? "700" : "600"} ${fs.toFixed(1)}px ${FONT}`;
      ctx.fillStyle = L.active ? "#ffffff" : "#c2d6db";
      ctx.fillText(fitLabel(ctx, L.text, L.budget), L.x, L.y);
    }
    ctx.globalAlpha = 1;
  }

  private loop() {
    const frame = () => {
      if (!this.alive) return;
      if (this.needsDraw) { this.needsDraw = false; this.draw(); }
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
  private nodeAt(cx: number, cy: number): Node | null {
    let best: Node | null = null, bestD = 24;
    for (const n of this.nodes) {
      if (!n.visible || n.dim) continue;
      const gr = this.groupOf[n.l.group];
      const box = this.boxes.find((b) => b.gr === gr);
      if (!box) continue;
      const p = this.toScreen({ x: n.l.x, y: box.y + (n.l.y - gr.g.y) });
      const d = Math.hypot(p.x - cx, p.y - cy);
      if (d < Math.max(n.l.r * this.zoom + 8, 11) && d < bestD) { best = n; bestD = d; }
    }
    return best;
  }

  private headerAt(cx: number, cy: number): Group | null {
    const wpt = this.toWorld(cx, cy);
    for (const b of this.boxes) {
      if (wpt.x >= b.x && wpt.x <= b.x + b.w && wpt.y >= b.y && wpt.y <= b.y + Math.min(HEADER, b.h)) return b.gr;
    }
    return null;
  }

  private bind() {
    const cv = this.canvas;
    this.ro = new ResizeObserver(() => { this.resize(); this.fit(); });
    this.ro.observe(cv);
    const local = (e: PointerEvent | WheelEvent) => {
      const rect = cv.getBoundingClientRect();
      return { cx: e.clientX - rect.left, cy: e.clientY - rect.top };
    };
    const move = (e: PointerEvent) => {
      const { cx, cy } = local(e);
      if (this.drag) {
        this.cam.x -= (cx - this.drag.px) / this.zoom;
        this.cam.y -= (cy - this.drag.py) / this.zoom;
        this.drag.px = cx; this.drag.py = cy; this.drag.moved = true;
        this.needsDraw = true;
        return;
      }
      const hit = this.nodeAt(cx, cy);
      const hg = hit ? null : this.headerAt(cx, cy);
      if (hit !== this.hover || hg !== this.hoverGroup) {
        this.hover = hit; this.hoverGroup = hg;
        cv.style.cursor = hit || hg ? "pointer" : "grab";
        this.needsDraw = true;
      }
    };
    const down = (e: PointerEvent) => {
      const { cx, cy } = local(e);
      cv.setPointerCapture(e.pointerId);
      this.drag = { px: cx, py: cy, moved: false };
    };
    const up = (e: PointerEvent) => {
      const { cx, cy } = local(e);
      if (this.drag && !this.drag.moved) {
        const hit = this.nodeAt(cx, cy);
        if (hit) this.select(hit.k.id);
        else {
          const gr = this.headerAt(cx, cy);
          if (gr) this.toggleGroup(gr.g.id);
          else if (this.selected) this.select(null);
        }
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
    const key = (e: KeyboardEvent) => {
      if (e.key === "+" || e.key === "=") { e.preventDefault(); this.zoomBy(1.18); }
      if (e.key === "-" || e.key === "_") { e.preventDefault(); this.zoomBy(0.85); }
      if (e.key === "0") { e.preventDefault(); this.fit(); }
      if (e.key === "Escape") this.select(null);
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
