// Compile job (prototype screens 06 to 11): one card per pipeline stage with live progress
// and the stage's own log lines, polled from GET /jobs/{id} while the job is unfinished.
import { useEffect, useState } from "react";
import { Link, useOutletContext, useParams } from "react-router-dom";
import { api, Job, StageEvent } from "../api";
import { clock, duration, mins, plural } from "../format";
import { usePoll } from "../hooks";
import { stageInfo } from "../stages";
import { ViewHead } from "../components/Shell";
import { Badge, Bar, Icon, Metric, Notice, Tone } from "../components/ui";

type CardState = "done" | "running" | "failed" | "blocked" | "queued";

/** Log lines can be long (merge lists every hidden concept); the card shows the start. */
const clamp = (line: string, max = 280) => (line.length > max ? line.slice(0, max - 1).trimEnd() + "…" : line);

const LIVE = new Set(["queued", "running", "waiting_for_gpu"]);

function cardState(job: Job, ev: StageEvent | undefined): CardState {
  if (!ev) return "queued";
  if (ev.status === "failed") return job.status === "waiting_for_gpu" ? "blocked" : "failed";
  return ev.status;
}

function StageCard({ plug, index, job, ev, onRetry }: {
  plug: string; index: number; job: Job; ev?: StageEvent; onRetry: () => void;
}) {
  const info = stageInfo(plug);
  const st = cardState(job, ev);
  const icon = { done: "check", running: "circle-notch", failed: "warning", blocked: "pause", queued: "clock" }[st];
  const label = { done: "Done", running: "Running", failed: "Stopped", blocked: "Waiting", queued: "Queued" }[st];
  const tone: Tone = st === "done" ? "ok" : st === "running" ? "run" : st === "failed" ? "fail" : "idle";
  const pct = ev && ev.of ? (ev.done / ev.of) * 100 : 0;
  const lastLog = ev?.log?.length ? ev.log[ev.log.length - 1] : "";
  const body =
    st === "done" ? (lastLog ? clamp(lastLog) : `Done in ${duration(ev!.seconds)}.`)
      : st === "running" ? (ev!.detail ? `Working on ${ev!.detail}.` : "Starting.")
        : st === "failed" ? (job.error?.split("\n")[0] ?? "This stage stopped.")
          : st === "blocked" ? "Waiting. The lab GPU is not reachable, so this stage resumes when it is back."
            : info.idle;
  return (
    <div className="stage" data-state={st}>
      <div className="stage__icon"><Icon name={icon} bold={st === "done"} /></div>
      <div className="min0">
        <h3><span className="stage__n mono">A{index + 1}</span>{info.title}</h3>
        <p className="stage__tool">{info.tool} <span className="mono dim">· {plug}</span></p>
        <p>{body}</p>
        {st === "running" && <Bar pct={pct} running />}
        {(st === "done" || st === "running" || st === "failed") && ev && (() => {
          // a finished stage already shows its last line as the summary above
          const lines = (st === "done" ? ev.log.slice(0, -1) : ev.log).slice(-3);
          return lines.length > 0 && (
            <div className="stage__log">
              {lines.map((line, i) => <code key={i}>{clamp(line)}</code>)}
            </div>
          );
        })()}
        {st === "failed" && (
          <div className="q__actions">
            <button className="btn btn--primary btn--sm" type="button" onClick={onRetry}>
              <Icon name="arrow-clockwise" />Retry</button>
            <Link className="btn btn--ghost btn--sm" to="/new">Submit A Different Playlist</Link>
          </div>
        )}
        {ev && st !== "queued" && (
          <p className="mono dim" style={{ fontSize: "var(--t-micro)", marginTop: "var(--s-2)" }}>
            {st === "running" ? "running for " : "took "}{duration(ev.seconds)}
          </p>
        )}
      </div>
      <div className="stage__side"><Badge tone={tone}>{label}</Badge></div>
    </div>
  );
}

function useNow(active: boolean) {
  const [now, setNow] = useState(Date.now());
  useEffect(() => {
    if (!active) return;
    const t = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(t);
  }, [active]);
  return now;
}

export function Compile() {
  const { id = "" } = useParams();
  const { openRail } = useOutletContext<{ openRail: () => void }>();
  const [attempt, setAttempt] = useState(0);         // a retry restarts the live polling
  const { data: job, error } = usePoll(() => api.job(id), 1000, (j) => !j || LIVE.has(j.status), [id, attempt]);
  const [retryError, setRetryError] = useState<string | null>(null);
  const retry = () => api.retry(id).then(() => { setRetryError(null); setAttempt((n) => n + 1); },
    (e) => setRetryError(e instanceof Error ? e.message : String(e)));
  const live = !!job && LIVE.has(job.status);
  const now = useNow(live);
  const [copied, setCopied] = useState(false);

  const tools = (
    <button className="btn btn--outline btn--sm" type="button" onClick={() => {
      navigator.clipboard?.writeText(location.href).then(() => {
        setCopied(true);
        setTimeout(() => setCopied(false), 2000);
      });
    }}>
      <Icon name={copied ? "check" : "link-simple"} />{copied ? "Copied" : "Copy Status Link"}
    </button>
  );
  const head = (title: string) => (
    <ViewHead crumb={<><Link to="/new">Courses</Link><Icon name="caret-right" /></>} title={title}
      tools={tools} onOpenRail={openRail} />
  );

  if (!job) {
    return (
      <>
        {head("Compiling")}
        <div className="view-body"><main id="main" className="wrap status-page">
          {error ? <Notice tone="fail" icon="x-circle" title="This compile job could not be loaded">{error}</Notice>
            : <p className="dim">Loading the job…</p>}
        </main></div>
      </>
    );
  }

  const meta = job.meta;
  const started = Date.parse(job.created_at);
  const ended = job.finished_at ? Date.parse(job.finished_at) : now;
  const elapsed = Math.max(0, (ended - started) / 1000);
  // compute time of the run that built the graph (a retried job also waited in between)
  const stageSeconds = job.stages.reduce((sum, s) => sum + s.seconds, 0);
  const byName = new Map(job.stages.map((s) => [s.name, s]));
  const plan = job.pipeline.length ? job.pipeline : job.stages.map((s) => s.name);
  const remote = job.config.includes("remote");
  const badge: Record<string, [Tone, string, string]> = {
    queued: ["idle", "clock", "Queued"],
    running: ["run", "circle-notch", "Compiling"],
    waiting_for_gpu: ["idle", "plugs", "Waiting for the GPU"],
    ready: ["ok", "check-circle", "Compiled and cached"],
    failed: ["fail", "x-circle", "Failed"],
  };
  const [tone, icon, text] = badge[job.status];

  return (
    <>
      {head(job.status === "ready" ? "Compile report" : "Compiling")}
      <div className="view-body"><main id="main" className="wrap status-page">
        <div className="status-head">
          <div className="min0">
            <h1>{job.title}</h1>
            <p className="status-src">
              <Icon name="youtube-logo" />
              <span className="truncate">
                {[meta.channel, meta.videos != null && plural(meta.videos, "video"),
                  meta.duration_s != null && mins(meta.duration_s / 60)].filter(Boolean).join(" · ")}
              </span>
            </p>
          </div>
          <Badge tone={tone} icon={icon} id="job-badge">{text}</Badge>
        </div>

        <div className="status-meta">
          <Metric value={meta.videos ?? "?"} label="videos" />
          <Metric value={meta.duration_s != null ? mins(meta.duration_s / 60) : "?"} label="of lectures" />
          <Metric value={job.status === "ready" ? duration(stageSeconds)
            : job.status === "waiting_for_gpu" ? "paused" : job.status === "failed" ? "stopped" : clock(elapsed)}
            label={job.status === "ready" ? "compile time" : live ? `elapsed · ${Math.round(job.progress * 100)}% done` : "elapsed"} />
          <Metric value={remote ? "RTX 3080" : "this PC"}
            label={remote ? "lab GPU API" : `local pipeline (${job.config.split("/").pop()})`} />
        </div>

        {live && <div style={{ marginBottom: "var(--s-6)" }}><Bar pct={job.progress * 100} running /></div>}

        {job.status === "waiting_for_gpu" && (
          <Notice tone="info" icon="plugs" title="The lab GPU is not reachable. Nothing is lost.">
            This job stays in the queue and resumes where it stopped
            {job.retry_at && `; the worker tries again at ${new Date(job.retry_at).toLocaleTimeString()}`}.
            Finished stages are cached, so the retry does not repeat them. ({job.error})
          </Notice>
        )}
        {job.status === "failed" && (
          <Notice tone="fail" icon="x-circle" title="The compile stopped">
            {job.error?.split("\n")[0]}
          </Notice>
        )}
        {job.status === "queued" && (
          <Notice tone="info" icon="clock" title="Queued">
            The compile worker picks this job up in a moment. If nothing happens, check that it is running
            (python -m modules.platform.worker.run).
          </Notice>
        )}
        {error && live && <Notice tone="warn" icon="warning" title="Live updates paused">{error}</Notice>}
        {retryError && <Notice tone="fail" icon="x-circle" title="The retry was refused">{retryError}</Notice>}

        <div className="stages" aria-live="polite" aria-label="Compile progress">
          {plan.map((plug, i) => (
            <StageCard key={plug} plug={plug} index={i} job={job} ev={byName.get(plug)} onRetry={retry} />
          ))}
        </div>

        {job.status === "ready" && job.graph_summary && (
          <div className="report-next">
            <div>
              <strong>Ready for learners</strong>
              <p>{plural(job.graph_summary.concepts, "concept")} ({job.graph_summary.hidden} used but never
                taught), {plural(job.graph_summary.edges, "prerequisite link")} and{" "}
                {plural(job.graph_summary.segments, "segment")} across {plural(job.graph_summary.videos, "video")}.
                The map is cached: anyone who submits this playlist starts from it.</p>
            </div>
            <div className="q__actions">
              <Link className="btn btn--primary btn--sm" to={`/course/${job.job_id}/player`}>
                <Icon name="play" fill />Play The Course
              </Link>
              <Link className="btn btn--outline btn--sm" to={`/course/${job.job_id}/map`}>
                <Icon name="graph" />Inspect The Graph
              </Link>
            </div>
          </div>
        )}

        <p className="status__foot">
          {job.status === "ready"
            ? "This course was compiled once and is cached. Every learner who submits the same playlist starts from this map; only their path through it is personal."
            : "The compile runs on our side and the job is queued, so closing the tab changes nothing. When it finishes the course is cached."}
        </p>
      </main></div>
    </>
  );
}
