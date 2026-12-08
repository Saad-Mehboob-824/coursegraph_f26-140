// The "after" screen: the whole course plays through, video after video, in a player
// with the page's own controls, and the map follows. The segment and the concept being
// taught right now are highlighted on the scrub bar, in the chapter list and on the map;
// a click on a map node or a chapter line seeks the player there, across videos.
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Link, useOutletContext, useParams, useSearchParams } from "react-router-dom";
import { api, type ChapterSegment, type CourseBundle, type GraphVideo } from "../api";
import { clock, mins, plural } from "../format";
import { usePoll } from "../hooks";
import { LayeredGraph } from "../graph/layered";
import { buildMap, type CourseMap as MapData, type MapConcept, unitHex } from "../graph/model";
import { createPlayer, type PlayerAdapter } from "../player/adapter";
import { ViewHead } from "../components/Shell";
import { Icon, Notice } from "../components/ui";

const RATES = [0.75, 1, 1.25, 1.5, 2];

interface Position { video: number; time: number }

function segmentAt(bundle: CourseBundle, video: number, t: number): ChapterSegment | null {
  const segs = bundle.chapters[video]?.segments ?? [];
  return segs.find((s) => s.start <= t && t < s.end) ?? (t >= (segs[segs.length - 1]?.end ?? 0) ? segs[segs.length - 1] ?? null : null);
}

/** The concept the lecturer is on: the latest one taught in this segment up to now. */
function conceptAt(seg: ChapterSegment | null, t: number): string | null {
  if (!seg || !seg.concepts.length) return null;
  const started = seg.concepts.filter((c) => c.at != null && c.at <= t + 0.5).sort((a, b) => (b.at ?? 0) - (a.at ?? 0));
  return (started[0] ?? seg.concepts[0]).id;
}

function ScrubBar({ segments, duration, time, current, onSeek }: {
  segments: ChapterSegment[]; duration: number; time: number; current: ChapterSegment | null; onSeek: (t: number) => void;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const total = Math.max(duration, segments[segments.length - 1]?.end ?? 1, 1);
  const pct = (s: number) => `${Math.min(100, Math.max(0, (s / total) * 100))}%`;
  const seekFrom = (clientX: number) => {
    const rect = ref.current!.getBoundingClientRect();
    onSeek(((clientX - rect.left) / rect.width) * total);
  };
  return (
    <div className="pv__scrub" ref={ref} role="slider" aria-label="Position in the video" aria-valuemin={0}
      aria-valuemax={Math.round(total)} aria-valuenow={Math.round(time)} tabIndex={0}
      onPointerDown={(e) => { (e.target as HTMLElement).setPointerCapture?.(e.pointerId); seekFrom(e.clientX); }}
      onPointerMove={(e) => { if (e.buttons & 1) seekFrom(e.clientX); }}
      onKeyDown={(e) => {
        if (e.key === "ArrowRight") onSeek(time + 5);
        if (e.key === "ArrowLeft") onSeek(time - 5);
      }}>
      {segments.map((s) => (
        <span key={s.id} className={`pv__band${current?.id === s.id ? " is-current" : ""}${s.kind !== "lecture" ? " is-" + s.kind : ""}`}
          style={{ left: pct(s.start), width: pct(s.end - s.start) }} title={`${clock(s.start)} ${s.title || "segment " + s.index}`} />
      ))}
      {segments.flatMap((s) => s.concepts.filter((c) => c.at != null).map((c) => (
        <span key={c.id + s.id} className="pv__tick" style={{ left: pct(c.at!) }} title={c.name} />
      )))}
      <span className="pv__played" style={{ width: pct(time) }} />
      <span className="pv__head" style={{ left: pct(time) }} />
    </div>
  );
}

function Chapters({ bundle, map, pos, currentSeg, onSeek, listRef }: {
  bundle: CourseBundle; map: MapData; pos: Position; currentSeg: ChapterSegment | null;
  onSeek: (video: number, t: number) => void; listRef: React.RefObject<HTMLDivElement>;
}) {
  const [open, setOpen] = useState<Record<number, boolean>>({});
  const isOpen = (i: number) => open[i] ?? i === pos.video;
  return (
    <div className="pv__chapters" ref={listRef}>
      {bundle.chapters.map((ch, i) => {
        const unit = i + 1;
        const hex = unitHex(unit);
        const taught = ch.segments.reduce((n, s) => n + s.concepts.length, 0);
        return (
          <section key={ch.video.id} className={`pv__chapter${i === pos.video ? " is-current" : ""}`}>
            <button type="button" className="pv__chapter-head" aria-expanded={isOpen(i)}
              onClick={() => setOpen({ ...open, [i]: !isOpen(i) })}>
              <span className="pv__unit" style={{ background: hex }}>{unit}</span>
              <span className="min0 grow">
                <span className="pv__chapter-title truncate">{ch.video.title}</span>
                <span className="pv__chapter-meta">{mins(ch.video.duration_s / 60)} · {plural(taught, "concept")}</span>
              </span>
              <Icon name={isOpen(i) ? "caret-up" : "caret-down"} />
            </button>
            {isOpen(i) && (
              <ol className="pv__segments">
                {ch.segments.map((s) => {
                  const now = currentSeg?.id === s.id && i === pos.video;
                  return (
                    <li key={s.id} data-current={now || undefined}>
                      <div role="button" tabIndex={0} className="pv__segment" onClick={() => onSeek(i, s.start)}
                        onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); onSeek(i, s.start); } }}
                        aria-current={now ? "true" : undefined}>
                        <span className="seg__time mono">{clock(s.start)}</span>
                        <span className="min0 grow">
                          <span className="pv__segment-title truncate">{s.title || (s.kind === "lecture" ? `Segment ${s.index}` : s.kind)}</span>
                          {s.concepts.length > 0 && (
                            <span className="pv__segment-concepts">
                              {s.concepts.map((c) => (
                                <button key={c.id} type="button" className="pv__concept-chip" title={map.byId[c.id]?.definition || c.name}
                                  onClick={(e) => { e.stopPropagation(); onSeek(i, c.at ?? s.start); }}>
                                  {c.name}
                                </button>
                              ))}
                            </span>
                          )}
                        </span>
                        {now && <Icon name="play-circle" fill />}
                      </div>
                    </li>
                  );
                })}
              </ol>
            )}
          </section>
        );
      })}
    </div>
  );
}

export function Player() {
  const { id = "" } = useParams();
  const [params] = useSearchParams();            // ?v=<video id>&t=<seconds> opens at a moment
  const { openRail } = useOutletContext<{ openRail: () => void }>();
  const { data: bundle, error } = usePoll(() => api.course(id), 0, () => false, [id]);
  const map = useMemo(() => (bundle ? buildMap(bundle) : null), [bundle]);
  const startAt = useMemo(() => {
    if (!bundle) return null;
    const v = params.get("v"), t = Number(params.get("t") ?? 0);
    const vi = v ? bundle.chapters.findIndex((ch) => ch.video.id === v) : -1;
    return vi >= 0 ? { video: vi, time: isFinite(t) ? t : 0 } : null;
  }, [bundle, params]);

  const stageRef = useRef<HTMLDivElement>(null);
  const playerRef = useRef<PlayerAdapter | null>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const graphRef = useRef<LayeredGraph | null>(null);
  const listRef = useRef<HTMLDivElement>(null);
  const pendingSeek = useRef<Position | null>(null);   // a seek waiting for its video to load

  const [pos, setPos] = useState<Position>({ video: 0, time: 0 });
  const applied = useRef(false);
  useEffect(() => {
    if (startAt && !applied.current) {
      applied.current = true;
      pendingSeek.current = startAt;
      setPos(startAt);
    }
  }, [startAt]);
  const [playing, setPlaying] = useState(false);
  const [duration, setDuration] = useState(0);
  const [rate, setRate] = useState(1);
  const [autoplay, setAutoplay] = useState(true);
  const [mapView, setMapView] = useState<"unit" | "all">("unit");
  const [selected, setSelected] = useState<MapConcept | null>(null);
  const [playerError, setPlayerError] = useState<string | null>(null);

  const video: GraphVideo | undefined = bundle?.chapters[pos.video]?.video;
  const currentSeg = bundle ? segmentAt(bundle, pos.video, pos.time) : null;
  const currentConceptId = conceptAt(currentSeg, pos.time);
  const currentConcept = currentConceptId && map ? map.byId[currentConceptId] : null;

  const seekTo = useCallback((videoIndex: number, t: number) => {
    if (!bundle) return;
    const p = playerRef.current;
    if (videoIndex !== pos.video) {
      pendingSeek.current = { video: videoIndex, time: t };
      setPos({ video: videoIndex, time: t });
      return;
    }
    p?.seek(t);
    setPos((cur) => ({ ...cur, time: t }));
  }, [bundle, pos.video]);

  // the player: one adapter for the course; a new video is loaded into it
  useEffect(() => {
    if (!bundle || !stageRef.current || !video) return;
    const source = video.source === "file" ? "file" : "youtube";
    if (!playerRef.current || playerRef.current.kind !== source) {
      playerRef.current?.destroy();
      playerRef.current = createPlayer(stageRef.current, source, {
        onTime: (t) => setPos((cur) => (Math.abs(cur.time - t) < 0.2 ? cur : { ...cur, time: t })),
        onState: setPlaying,
        onEnded: () => {
          setPos((cur) => {
            if (!autoplayRef.current || cur.video + 1 >= bundle.chapters.length) return cur;
            pendingSeek.current = { video: cur.video + 1, time: 0 };
            return { video: cur.video + 1, time: 0 };
          });
        },
        onReady: (d) => { if (d) setDuration(d); },
      });
    }
    const waiting = pendingSeek.current;
    const start = waiting && waiting.video === pos.video ? waiting.time : 0;
    if (waiting && waiting.video === pos.video) pendingSeek.current = null;
    playerRef.current.load(video, start, pos.video > 0 || start > 0);
    setDuration(video.duration_s || 0);
    setPos((cur) => ({ ...cur, time: start }));
    const t = window.setTimeout(() => {
      if (stageRef.current?.getAttribute("data-error")) setPlayerError(stageRef.current.getAttribute("data-error"));
    }, 16000);
    return () => window.clearTimeout(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [bundle, video?.id]);
  const autoplayRef = useRef(autoplay);
  autoplayRef.current = autoplay;
  useEffect(() => () => { playerRef.current?.destroy(); playerRef.current = null; }, []);
  useEffect(() => { playerRef.current?.setRate(rate); }, [rate]);

  // the map, read from the layout the pipeline computed
  useEffect(() => {
    if (!bundle?.layout || !map || !canvasRef.current) return;
    const g = new LayeredGraph(canvasRef.current, bundle.layout, map, {
      ambient: true,
      onSelect: (k) => {
        setSelected(k);
        if (k?.teaching) {
          const vi = bundle.chapters.findIndex((ch) => ch.video.id === k.teaching!.video_id);
          if (vi >= 0) seekToRef.current(vi, k.taughtAt ?? k.teaching.start);
        }
      },
    });
    graphRef.current = g;
    return () => { g.destroy(); graphRef.current = null; };
  }, [bundle, map]);
  const seekToRef = useRef(seekTo);
  seekToRef.current = seekTo;
  useEffect(() => {
    const g = graphRef.current;
    if (!g) return;
    g.setView(mapView === "unit" ? `unit-${pos.video + 1}` : "all");
  }, [mapView, pos.video, bundle]);
  useEffect(() => { graphRef.current?.setCurrent(currentConceptId); }, [currentConceptId]);

  // keep the current segment in sight in the chapter list
  useEffect(() => {
    const el = listRef.current?.querySelector<HTMLElement>("[data-current]");
    el?.scrollIntoView({ block: "nearest", behavior: "smooth" });
  }, [currentSeg?.id]);

  // keyboard: space plays, arrows seek, n/p step segments
  const stepSegment = useCallback((dir: 1 | -1) => {
    if (!bundle) return;
    const segs = bundle.chapters[pos.video].segments;
    const i = currentSeg ? segs.findIndex((s) => s.id === currentSeg.id) : -1;
    const j = i + dir;
    if (j >= 0 && j < segs.length) seekTo(pos.video, segs[j].start);
    else if (dir > 0 && pos.video + 1 < bundle.chapters.length) seekTo(pos.video + 1, 0);
    else if (dir < 0 && pos.video > 0) {
      const prev = bundle.chapters[pos.video - 1].segments;
      seekTo(pos.video - 1, prev[prev.length - 1]?.start ?? 0);
    }
  }, [bundle, pos.video, currentSeg, seekTo]);
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement).closest("input, textarea, select, canvas")) return;
      if (e.key === " ") { e.preventDefault(); playing ? playerRef.current?.pause() : playerRef.current?.play(); }
      if (e.key === "ArrowRight") seekTo(pos.video, pos.time + 5);
      if (e.key === "ArrowLeft") seekTo(pos.video, pos.time - 5);
      if (e.key === "n") stepSegment(1);
      if (e.key === "p") stepSegment(-1);
    };
    document.addEventListener("keydown", key);
    return () => document.removeEventListener("keydown", key);
  }, [playing, pos, seekTo, stepSegment]);

  const title = bundle?.title ?? "Course";
  const crumb = <><Link to={`/course/${id}/map`}>{title}</Link><Icon name="caret-right" /></>;
  const tools = bundle && (
    <>
      <span className="chip"><span className="mono">{bundle.chapters.length}</span> videos</span>
      <span className="chip"><span className="mono">{bundle.graph.concepts.length}</span> concepts</span>
      <Link className="btn btn--outline btn--sm" to={`/course/${id}/map`}><Icon name="graph" />Full map</Link>
    </>
  );

  if (!bundle || !map) {
    return (
      <>
        <ViewHead crumb={<><Link to="/new">Courses</Link><Icon name="caret-right" /></>} title="Preview player" onOpenRail={openRail} />
        <div className="view-body"><main id="main" className="wrap status-page">
          {error ? <Notice tone="fail" icon="x-circle" title="This course could not be loaded">{error}</Notice>
            : <p className="dim">Loading the course…</p>}
        </main></div>
      </>
    );
  }

  const unit = pos.video + 1;
  const segs = bundle.chapters[pos.video].segments;
  const courseTotal = bundle.chapters.reduce((s, ch) => s + (ch.video.duration_s || 0), 0);
  const courseBefore = bundle.chapters.slice(0, pos.video).reduce((s, ch) => s + (ch.video.duration_s || 0), 0);

  return (
    <>
      <ViewHead crumb={crumb} title="Preview player" tools={tools} onOpenRail={openRail} />
      <div className="view-body pv">
        <main id="main" className="pv__main">
          <div className="pv__stage-wrap">
            <div className="pv__stage" ref={stageRef} data-kind={video?.source === "file" ? "file" : "youtube"} />
            <div className="pv__overlay pv__overlay--top">
              <span className="pv__pill"><span className="pv__unit" style={{ background: unitHex(unit) }}>{unit}</span>
                <span className="truncate">{video?.title}</span></span>
              {currentConcept && (
                <span className="pv__pill pv__pill--teach"><Icon name="diamond" fill />Teaching <strong>{currentConcept.label}</strong></span>
              )}
            </div>
            {playerError && <div className="pv__overlay pv__overlay--error"><Notice tone="warn" icon="warning" title="The video player could not start">{playerError}</Notice></div>}
          </div>

          <div className="pv__controls">
            <button className="btn btn--primary btn--icon" type="button" aria-label={playing ? "Pause" : "Play"}
              onClick={() => (playing ? playerRef.current?.pause() : playerRef.current?.play())}>
              <Icon name={playing ? "pause" : "play"} fill />
            </button>
            <button className="btn btn--ghost btn--icon btn--sm" type="button" aria-label="Previous segment" title="Previous segment (p)" onClick={() => stepSegment(-1)}><Icon name="skip-back" /></button>
            <button className="btn btn--ghost btn--icon btn--sm" type="button" aria-label="Next segment" title="Next segment (n)" onClick={() => stepSegment(1)}><Icon name="skip-forward" /></button>
            <span className="mono pv__time">{clock(pos.time)} / {clock(duration || video?.duration_s || 0)}</span>
            <div className="grow min0">
              <ScrubBar segments={segs} duration={duration || video?.duration_s || 0} time={pos.time} current={currentSeg}
                onSeek={(t) => seekTo(pos.video, t)} />
            </div>
            <label className="pv__rate">
              <span className="sr-only">Speed</span>
              <select className="select" value={rate} onChange={(e) => setRate(+e.target.value)}>
                {RATES.map((r) => <option key={r} value={r}>{r}×</option>)}
              </select>
            </label>
            <button className="gx__toggle" type="button" aria-pressed={autoplay} title="Play the next video when this one ends"
              onClick={() => setAutoplay(!autoplay)}><Icon name="playlist" />Autoplay</button>
          </div>

          <div className="pv__now">
            <div className="min0 grow">
              <p className="eyebrow">Now · video {unit} of {bundle.chapters.length} · {clock(courseBefore + pos.time)} of {mins(courseTotal / 60)} in the course</p>
              <h2>{currentSeg?.title || (currentSeg ? `Segment ${currentSeg.index}` : "Between segments")}</h2>
              {currentSeg && <p className="dim">{clock(currentSeg.start)} to {clock(currentSeg.end)} · {mins((currentSeg.end - currentSeg.start) / 60)}
                {currentSeg.kind !== "lecture" && ` · ${currentSeg.kind}`}</p>}
              {currentSeg && currentSeg.concepts.length > 0 && (
                <div className="chip-row" style={{ marginTop: "var(--s-3)" }}>
                  {currentSeg.concepts.map((c) => (
                    <button key={c.id} type="button" className={`chip${c.id === currentConceptId ? " chip--accent" : ""}`}
                      onClick={() => { seekTo(pos.video, c.at ?? currentSeg.start); graphRef.current?.focusById(c.id); }}>
                      <Icon name="diamond" fill={c.id === currentConceptId} />{c.name}
                    </button>
                  ))}
                </div>
              )}
              {currentConcept?.definition && <p className="pv__definition">“{currentConcept.definition}”</p>}
            </div>
            {(selected ?? currentConcept) && (() => {
              const k = selected ?? currentConcept!;
              return (
                <aside className="pv__concept">
                  <p className="eyebrow">{selected ? "Selected on the map" : "Concept on screen"}</p>
                  <h3>{k.label}</h3>
                  <p className="dim" style={{ fontSize: "var(--t-xs)" }}>
                    {k.taught && k.teaching ? `Taught in video ${k.unit} at ${clock(k.taughtAt ?? k.teaching.start)}` : "Used but never taught in this course"}
                    {k.prereqs.length > 0 && ` · ${plural(k.prereqs.length, "prerequisite")}`}
                    {k.dependents.length > 0 && ` · unlocks ${k.dependents.length}`}
                  </p>
                  {k.prereqs.length > 0 && (
                    <div className="chip-row" style={{ marginTop: "var(--s-2)" }}>
                      {k.prereqs.map((p) => map.byId[p]).filter(Boolean).map((p) => (
                        <button key={p.id} type="button" className="chip" onClick={() => graphRef.current?.focusById(p.id)}>
                          <Icon name="arrow-up-left" />{p.label}
                        </button>
                      ))}
                    </div>
                  )}
                  {selected && <button className="btn btn--ghost btn--sm" type="button" style={{ marginTop: "var(--s-2)" }}
                    onClick={() => { setSelected(null); graphRef.current?.select(null); }}>Back to the current concept</button>}
                </aside>
              );
            })()}
          </div>

          <div className="pv__map">
            <div className="pv__map-head">
              <span className="eyebrow">Course map · {mapView === "unit" ? `around video ${unit}` : "whole course"}</span>
              <span className="grow" />
              <button className="gx__toggle" type="button" aria-pressed={mapView === "unit"} onClick={() => setMapView("unit")}>This video</button>
              <button className="gx__toggle" type="button" aria-pressed={mapView === "all"} onClick={() => setMapView("all")}>Whole course</button>
              <button className="btn btn--ghost btn--icon btn--sm" type="button" aria-label="Fit map" onClick={() => graphRef.current?.fit()}><Icon name="corners-out" /></button>
            </div>
            {bundle.layout
              ? <canvas className="gx__canvas pv__canvas" ref={canvasRef} tabIndex={0} role="application"
                  aria-label="Course map. Click a concept to play the moment it is taught." />
              : <p className="dim" style={{ padding: "var(--s-4)" }}>This course was compiled without a layout. Rerun the pipeline with layout.layered.</p>}
            <p className="pv__hint faint">Click a concept to jump to where it is taught · click a video header to fold it · <kbd>space</kbd> play · <kbd>n</kbd> / <kbd>p</kbd> next or previous segment</p>
          </div>
        </main>

        <aside className="pv__side" aria-label="Chapters">
          <div className="pv__side-head">
            <h3>Chapters</h3>
            <span className="dim">{plural(bundle.graph.segments.length, "segment")} · {mins(courseTotal / 60)}</span>
          </div>
          <Chapters bundle={bundle} map={map} pos={pos} currentSeg={currentSeg} onSeek={seekTo} listRef={listRef} />
        </aside>
      </div>
    </>
  );
}
