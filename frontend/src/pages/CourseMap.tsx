// Course map (prototype screen 19): the layered map the pipeline laid out, one collapsible
// group per video in course order, with search, a view per video, soft-link and fold
// toggles, zoom, and the concept drawer with the evidence the compiler kept for each
// concept and link. A course compiled without a layout (v1 output) falls back to the v1
// depth-ranked canvas.
import { useEffect, useMemo, useRef, useState } from "react";
import { Link, useOutletContext, useParams } from "react-router-dom";
import { api, type GraphEdge, type GraphSegment, type Layout } from "../api";
import { clock, mins } from "../format";
import { usePoll } from "../hooks";
import { GraphCanvas } from "../graph/canvas";
import { LayeredGraph, shapeOf } from "../graph/layered";
import { buildMap, type CourseMap as MapData, type MapConcept, taughtFirst, unitHex } from "../graph/model";
import { ViewHead } from "../components/Shell";
import { Icon, Notice } from "../components/ui";

/** The node shape as a small SVG, for the drawer, search results and link rows. */
function Glyph({ unit, taught = true, size = 16 }: { unit: number; taught?: boolean; size?: number }) {
  const hex = unitHex(unit), shape = shapeOf(unit);
  const fill = taught ? hex : "none";
  const stroke = taught ? undefined : hex;
  const common = { fill, stroke, strokeWidth: taught ? undefined : 2, strokeDasharray: taught ? undefined : "3 2" };
  let d: JSX.Element;
  if (shape === "square") d = <rect x="5" y="5" width="14" height="14" rx="1.5" {...common} />;
  else if (shape === "diamond") d = <path d="M12 2.5 21.5 12 12 21.5 2.5 12Z" {...common} />;
  else if (shape === "triangle") d = <path d="M12 3 21 19.5H3Z" {...common} />;
  else if (shape === "circle") d = <circle cx="12" cy="12" r="8.5" {...common} />;
  else {
    const n = shape === "hexagon" ? 6 : 5;
    const pts = Array.from({ length: n }, (_, i) => {
      const a = (Math.PI * 2 * i) / n - Math.PI / 2;
      return `${(12 + Math.cos(a) * 9.4).toFixed(2)} ${(12 + Math.sin(a) * 9.4).toFixed(2)}`;
    });
    d = <path d={`M${pts.join("L")}Z`} {...common} />;
  }
  return <svg viewBox="0 0 24 24" width={size} height={size} aria-hidden="true" style={{ flex: "none" }}>{d}</svg>;
}

function SegmentLink({ map, seg, role, courseId, at }: { map: MapData; seg: GraphSegment; role: string; courseId: string; at?: number }) {
  const unit = map.videoOf(seg);
  const words = seg.text.split(/\s+/).slice(0, 12).join(" ");
  const t = Math.max(0, Math.floor(at ?? seg.start));
  return (
    <Link className="seg" to={`/course/${courseId}/player?v=${encodeURIComponent(seg.video_id)}&t=${t}`}>
      <span className="seg__time mono">{clock(at ?? seg.start)}</span>
      <span className="min0 grow">
        <span className="seg__title truncate">{seg.title ? seg.title : `“${words}…”`}</span>
        <span className="seg__meta">Video {unit?.id}, {clock(seg.start)} to {clock(seg.end)} · {mins((seg.end - seg.start) / 60)} · {role}</span>
      </span>
      <Icon name="play-circle" />
    </Link>
  );
}

function LinkRow({ map, edge, dir, onGoto }: {
  map: MapData; edge: GraphEdge; dir: "in" | "out"; onGoto: (id: string) => void;
}) {
  const other = map.byId[dir === "in" ? edge.prereq : edge.target];
  const first = taughtFirst(map, map.byId[edge.prereq], map.byId[edge.target]);
  const note = map.mention(edge.evidence_mention_id);
  if (!other) return null;
  return (
    <div className="lrow">
      <button className="lrow__name" type="button" onClick={() => onGoto(other.id)}>
        <Glyph unit={other.unit} taught={other.taught} size={11} />
        <span className="truncate">{other.label}</span>
      </button>
      {edge.status === "enforced"
        ? <span className="badge badge--ok"><Icon name="lock-simple" />Enforced</span>
        : <span className="badge badge--idle"><Icon name="dots-three" />Soft</span>}
      <span className="lrow__meta">
        <span className="conf">
          <span className="conf__bar"><span style={{ width: `${edge.probability * 100}%` }} /></span>
          <span className="mono">{edge.probability.toFixed(2)}</span>
        </span>
        {dir === "in" && first !== null && (
          <span>{first ? <><Icon name="check" />taught first</> : <><Icon name="arrow-u-up-left" />taught after</>}</span>
        )}
        {dir === "in" && !other.taught && <span>never taught</span>}
        {edge.support != null && edge.support > 1 && <span>{edge.support} segments</span>}
      </span>
      {note && <p className="lrow__note">“{note.quote}” ({clock(note.time)}){edge.reason ? ` · ${edge.reason}` : ""}</p>}
    </div>
  );
}

function Drawer({ map, concept, courseId, onClose, onGoto }: {
  map: MapData; concept: MapConcept | null; courseId: string; onClose: () => void; onGoto: (id: string) => void;
}) {
  const closeRef = useRef<HTMLButtonElement>(null);
  useEffect(() => { if (concept) closeRef.current?.focus(); }, [concept]);
  const k = concept;
  const ins = k ? k.prereqs.map((p) => map.edgeBetween(p, k.id)).filter((e): e is GraphEdge => !!e) : [];
  const outs = k ? k.dependents.map((d) => map.edgeBetween(k.id, d)).filter((e): e is GraphEdge => !!e) : [];
  const unit = k?.teaching ? map.videoOf(k.teaching) : undefined;
  const ev = k?.evidence;
  const evSeg = ev ? map.segment(ev.segment_id) : undefined;
  const evUnit = evSeg ? map.videoOf(evSeg) : undefined;
  return (
    <div className="drawer" id="concept-drawer" role="dialog" aria-modal="false" aria-labelledby="drawer-title"
      data-open={k ? "true" : "false"} hidden={!k}>
      {k && (
        <>
          <div className="drawer__head">
            <div className="concept-glyph"><Glyph unit={k.unit} taught={k.taught} /></div>
            <div className="grow min0">
              <h3 id="drawer-title">{k.label}</h3>
              <p className="dim" style={{ fontSize: "var(--t-xs)", marginTop: 3 }}>
                {k.taught && unit ? `Video ${unit.id} · ${unit.title}` : "Used in the playlist but never taught"}
                {` · depth ${k.depth}`}
                {k.mentions > 0 && ` · ${k.mentions} mentions`}
                {k.aliases.length > 0 && ` · also called ${k.aliases.join(", ")}`}
              </p>
            </div>
            <button className="btn btn--ghost btn--icon btn--sm" type="button" ref={closeRef}
              aria-label="Close concept detail" onClick={onClose}><Icon name="x" /></button>
          </div>
          <div className="drawer__body">
            {k.definition && (
              <div className="drawer__section">
                <h4>What it is</h4>
                <p>{k.definition}</p>
              </div>
            )}
            <div className="drawer__section">
              <h4>Evidence the compiler kept</h4>
              {ev ? (
                <blockquote className="quote">
                  <span className="quote__t mono">{clock(ev.time)}</span>
                  <p>“{ev.quote}”</p>
                  <cite>Video {evUnit?.id} · {evUnit?.title} · marked as {ev.role ?? "unlabelled"}</cite>
                </blockquote>
              ) : <p className="none">No quote was kept for this concept.</p>}
            </div>
            <div className="drawer__section">
              <h4>Where it is taught</h4>
              {k.teaching
                ? <div className="seg-list"><SegmentLink map={map} seg={k.teaching} role="Teaches it" courseId={courseId} at={k.taughtAt ?? undefined} /></div>
                : <p className="none">Not taught in this playlist. A learner who lacks it is pointed outside the course.</p>}
            </div>
            <div className="drawer__section">
              <h4>Prerequisites <span className="faint">{ins.filter((e) => e.status === "enforced").length} enforced</span></h4>
              {ins.length
                ? <div className="lrows">{ins.map((e) => <LinkRow key={e.prereq} map={map} edge={e} dir="in" onGoto={onGoto} />)}</div>
                : <p className="none">None. This is an entry point into the course.</p>}
            </div>
            <div className="drawer__section">
              <h4>Unlocks</h4>
              {outs.length
                ? <div className="lrows">{outs.map((e) => <LinkRow key={e.target} map={map} edge={e} dir="out" onGoto={onGoto} />)}</div>
                : <p className="none">Nothing downstream in this course.</p>}
            </div>
          </div>
        </>
      )}
    </div>
  );
}

function Legend({ soft }: { soft: boolean }) {
  return (
    <span className="gx__legend">
      <span className="lg"><svg width="22" height="8" aria-hidden="true"><path d="M1 4h20" stroke="#5f8794" strokeWidth="1.4" /></svg>enforced</span>
      {soft && <span className="lg"><svg width="22" height="8" aria-hidden="true"><path d="M1 4h20" stroke="#5f8794" strokeWidth="1.4" strokeDasharray="4 4" /></svg>soft</span>}
      <span className="lg"><svg width="12" height="12" aria-hidden="true"><circle cx="6" cy="6" r="4.6" fill="none" stroke="#74909b" strokeWidth="1.4" strokeDasharray="3 2" /></svg>never taught</span>
      <span className="lg">shape = video · rows = course order</span>
    </span>
  );
}

function SearchBox({ map, query, setQuery, onPick }: {
  map: MapData; query: string; setQuery: (q: string) => void; onPick: (id: string) => void;
}) {
  const hits = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return [];
    return map.concepts.filter((k) => k.label.toLowerCase().includes(q)
      || k.aliases.some((a) => a.toLowerCase().includes(q))).slice(0, 8);
  }, [query, map]);
  return (
    <div className="gx__search">
      <Icon name="magnifying-glass" />
      <label className="sr-only" htmlFor="gx-search">Search concepts</label>
      <input className="input" id="gx-search" type="search" autoComplete="off" spellCheck={false}
        placeholder="Find a concept…" value={query}
        onChange={(e) => setQuery(e.target.value)}
        onKeyDown={(e) => { if (e.key === "Escape") setQuery(""); }} />
      {query.trim() && (
        <div className="gx__results" id="gx-results">
          {hits.length ? hits.map((k) => (
            <button key={k.id} type="button" onClick={() => onPick(k.id)}>
              <Glyph unit={k.unit} taught={k.taught} size={12} />
              <span className="truncate">{k.label}</span>
              <span className="ch">{k.unit ? `video ${k.unit}` : "never taught"}</span>
            </button>
          )) : <p className="none">No concept matches that. Try a shorter term.</p>}
        </div>
      )}
    </div>
  );
}

/** The v1.1 explorer: the layered map from the layout artifact. */
function LayeredExplorer({ map, layout, courseId }: { map: MapData; layout: Layout; courseId: string }) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const graphRef = useRef<LayeredGraph | null>(null);
  const [selected, setSelected] = useState<MapConcept | null>(null);
  const [shown, setShown] = useState(map.counts.concepts);
  const [query, setQuery] = useState("");
  const [view, setView] = useState("all");
  const [soft, setSoft] = useState(true);
  const [folded, setFolded] = useState(false);

  useEffect(() => {
    const g = new LayeredGraph(canvasRef.current!, layout, map, {
      onSelect: (k) => setSelected(k),
      onView: (n) => setShown(n),
    });
    graphRef.current = g;
    return () => g.destroy();
  }, [map, layout]);

  useEffect(() => {
    const esc = (e: KeyboardEvent) => e.key === "Escape" && setSelected(null);
    document.addEventListener("keydown", esc);
    return () => document.removeEventListener("keydown", esc);
  }, []);

  const goto = (id: string) => {
    setQuery("");
    graphRef.current?.setQuery("");
    graphRef.current?.focusById(id);
  };

  return (
    <div className="gx" style={{ flex: 1, minHeight: 0 }}>
      <canvas className="gx__canvas" ref={canvasRef} tabIndex={0} role="application"
        aria-label="Course map, one row of concepts per video in course order. Click a concept for its detail, a video header to fold it, Escape to close." />
      <div className="gx__controls">
        <SearchBox map={map} query={query} setQuery={(q) => { setQuery(q); graphRef.current?.setQuery(q); }} onPick={goto} />
        <label className="sr-only" htmlFor="gx-view">Map view</label>
        <select className="select gx__select" id="gx-view" value={view}
          onChange={(e) => { setView(e.target.value); graphRef.current?.setView(e.target.value); }}>
          {layout.views.map((v) => <option key={v.id} value={v.id}>{v.id === "all" ? "Whole course" : `Around: ${v.title}`}</option>)}
        </select>
        <button className="gx__toggle" type="button" aria-pressed={soft} onClick={() => {
          setSoft(!soft);
          if (graphRef.current) { graphRef.current.showSoft = !soft; graphRef.current.setQuery(query); }
        }}><Icon name="dots-three" />Soft links</button>
        <button className="gx__toggle" type="button" aria-pressed={folded} onClick={() => {
          setFolded(!folded);
          graphRef.current?.collapseAll(!folded);
        }}><Icon name={folded ? "arrows-out-line-vertical" : "arrows-in-line-vertical"} />{folded ? "Unfold videos" : "Fold videos"}</button>
        <Link className="btn btn--primary btn--sm" to={`/course/${courseId}/player`}><Icon name="play" fill />Play the course</Link>
      </div>
      <div className="gx__zoom">
        <button type="button" aria-label="Zoom in" onClick={() => graphRef.current?.zoomBy(1.22)}><Icon name="plus" /></button>
        <button type="button" aria-label="Zoom out" onClick={() => graphRef.current?.zoomBy(0.82)}><Icon name="minus" /></button>
        <button type="button" aria-label="Fit map to view" onClick={() => graphRef.current?.fit()}><Icon name="corners-out" /></button>
      </div>
      <div className="gx__foot">
        <span className="mono gx-count">{shown} of {map.counts.concepts} concepts · {map.counts.links} links · {layout.groups.length} groups</span>
        <Legend soft={soft} />
        <span className="gx__hint">Drag to pan · scroll to zoom · <kbd>0</kbd> fits</span>
      </div>
      <Drawer map={map} concept={selected} courseId={courseId} onClose={() => { setSelected(null); graphRef.current?.select(null); }} onGoto={goto} />
    </div>
  );
}

/** v1's explorer, for a course compiled without a layout artifact. */
function DepthExplorer({ map, courseId }: { map: MapData; courseId: string }) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const graphRef = useRef<GraphCanvas | null>(null);
  const [selected, setSelected] = useState<MapConcept | null>(null);
  const [shown, setShown] = useState(map.counts.concepts - map.counts.unlinked);
  const [query, setQuery] = useState("");
  const [soft, setSoft] = useState(true);
  const [unlinked, setUnlinked] = useState(false);

  useEffect(() => {
    const g = new GraphCanvas(canvasRef.current!, map, {
      onSelect: (k) => setSelected(k),
      onFilter: (n) => setShown(n),
      onEscape: () => setSelected(null),
    });
    graphRef.current = g;
    return () => g.destroy();
  }, [map]);
  useEffect(() => { if (!selected && graphRef.current) graphRef.current.selected = null; }, [selected]);

  const goto = (id: string) => {
    setQuery("");
    graphRef.current?.applyFilter({ query: "" });
    graphRef.current?.focusById(id);
    if (!map.byId[id]?.linked) setUnlinked(true);
  };

  return (
    <div className="gx" style={{ flex: 1, minHeight: 0 }}>
      <canvas className="gx__canvas" ref={canvasRef} tabIndex={0} role="application"
        aria-label="Concept map. Tab moves between concepts, Enter opens the concept detail panel, Escape closes it." />
      <div className="gx__controls">
        <SearchBox map={map} query={query} setQuery={(q) => { setQuery(q); graphRef.current?.applyFilter({ query: q }); }} onPick={goto} />
        <button className="gx__toggle" type="button" aria-pressed={soft} onClick={() => {
          setSoft(!soft);
          if (graphRef.current) graphRef.current.showSoft = !soft;
        }}><Icon name="dots-three" />Soft links</button>
        <button className="gx__toggle" type="button" aria-pressed={unlinked} onClick={() => {
          setUnlinked(!unlinked);
          graphRef.current?.setShowUnlinked(!unlinked);
        }}><Icon name="circle-dashed" />Unlinked ({map.counts.unlinked})</button>
      </div>
      <div className="gx__zoom">
        <button type="button" aria-label="Zoom in" onClick={() => graphRef.current?.zoomBy(1.22)}><Icon name="plus" /></button>
        <button type="button" aria-label="Zoom out" onClick={() => graphRef.current?.zoomBy(0.82)}><Icon name="minus" /></button>
        <button type="button" aria-label="Fit map to view" onClick={() => {
          const g = graphRef.current;
          if (g) { g.autoFit = true; g.fit(); g.focusIndex = -1; }
        }}><Icon name="corners-out" /></button>
      </div>
      <div className="gx__foot">
        <span className="mono gx-count">{shown} of {map.counts.concepts} concepts · {map.counts.links} links · no layout (v1 drawing)</span>
        <Legend soft={soft} />
      </div>
      <Drawer map={map} concept={selected} courseId={courseId} onClose={() => setSelected(null)} onGoto={goto} />
    </div>
  );
}

export function CourseMap() {
  const { id = "" } = useParams();
  const { openRail } = useOutletContext<{ openRail: () => void }>();
  const { data, error } = usePoll(() => api.course(id), 0, () => false, [id]);
  const map = useMemo(() => (data ? buildMap(data) : null), [data]);
  const summary = data?.report?.summary;

  const crumb = <><Link to={id.startsWith("run:") ? "/new" : `/compile/${id}`}>{map?.title ?? "Course"}</Link><Icon name="caret-right" /></>;
  const tools = map && (
    <>
      <span className="chip"><span className="mono">{map.counts.concepts}</span> concepts</span>
      <span className="chip"><span className="mono">{map.counts.enforced}</span> enforced · <span className="mono">{map.counts.soft}</span> soft</span>
      <span className="chip"><span className="mono">{map.counts.hidden}</span> never taught</span>
      {summary && <span className="chip" title="share of concepts with no link"><span className="mono">{String(summary.isolated_pct)}%</span> isolated</span>}
    </>
  );
  return (
    <>
      <ViewHead crumb={crumb} title="Course map" tools={tools} onOpenRail={openRail} />
      {map && data ? (
        <div className="view-body" style={{ display: "flex" }}>
          {data.layout ? <LayeredExplorer map={map} layout={data.layout} courseId={id} /> : <DepthExplorer map={map} courseId={id} />}
        </div>
      ) : (
        <div className="view-body"><main id="main" className="wrap status-page">
          {error ? <Notice tone="fail" icon="x-circle" title="This course map could not be loaded">{error}</Notice>
            : <p className="dim">Loading the course map…</p>}
        </main></div>
      )}
    </>
  );
}
