// The application shell from the prototype: a rail that persists across navigation, and
// a view that each screen fills. "Your courses" lists real compile jobs from the API.
import { ReactNode, useEffect, useState } from "react";
import { Link, NavLink, Outlet } from "react-router-dom";
import { api, JobStatus, JobSummary, RunSummary } from "../api";
import { usePoll } from "../hooks";
import { BrandMark, Icon } from "./ui";

const SIDEBAR_KEY = "coursegraph.sidebar";

function readSidebar(): "open" | "collapsed" {
  try {
    return localStorage.getItem(SIDEBAR_KEY) === "collapsed" ? "collapsed" : "open";
  } catch {
    return "open";
  }
}

const DOT: Record<JobStatus, string> = {
  ready: "var(--accent)",
  running: "var(--state-run)",
  queued: "var(--state-run)",
  waiting_for_gpu: "var(--state-idle)",
  failed: "var(--state-fail)",
};

function CourseItem({ job }: { job: JobSummary }) {
  const badge = job.status === "running" ? `${Math.round(job.progress * 100)}%`
    : job.status === "queued" ? "queued" : job.status === "waiting_for_gpu" ? "GPU" : "";
  return (
    <NavLink className="rail__item rail__course" to={`/compile/${job.job_id}`} title={job.title}>
      <span className="glyph"><span className="dot" style={{ background: DOT[job.status] }} /></span>
      <span className="rail__label">{job.title}</span>
      {badge && <span className="rail__badge rail__label">{badge}</span>}
    </NavLink>
  );
}

/** A finished run folder (a fixture course, or a compile run on disk) opens straight in the map. */
function RunItem({ run }: { run: RunSummary }) {
  return (
    <NavLink className="rail__item rail__course" to={`/course/run:${encodeURIComponent(run.name)}/map`}
      title={`${run.title}: ${run.concepts} concepts, ${run.edges} links`}>
      <span className="glyph"><span className="dot" style={{ background: run.has_layout ? "var(--ch-2)" : "var(--state-idle)" }} /></span>
      <span className="rail__label">{run.title}</span>
      <span className="rail__badge rail__label">{run.name}</span>
    </NavLink>
  );
}

export function Shell() {
  const [sidebar, setSidebar] = useState(readSidebar);
  const [mobileOpen, setMobileOpen] = useState(false);
  const { data: jobs } = usePoll(api.jobs, 4000);
  const { data: runs } = usePoll(api.runs, 15000);

  useEffect(() => {
    try {
      localStorage.setItem(SIDEBAR_KEY, sidebar);
    } catch {
      /* private window: the choice just is not remembered */
    }
  }, [sidebar]);

  const collapsed = sidebar === "collapsed";
  return (
    <div className="shell" data-sidebar={sidebar} data-mobile-rail={mobileOpen ? "open" : undefined}>
      <aside className="rail" aria-label="Primary" onClick={(e) => {
        if ((e.target as HTMLElement).closest("a[href]")) setMobileOpen(false);
      }}>
        <div className="rail__head">
          <Link className="rail__brand" to="/new" title="CourseGraph">
            <BrandMark />
            <span className="rail__label">CourseGraph</span>
          </Link>
          <button className="rail__collapse" type="button"
            aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"}
            title={collapsed ? "Expand sidebar" : "Collapse sidebar"}
            onClick={() => setSidebar(collapsed ? "open" : "collapsed")}>
            <Icon name={collapsed ? "sidebar-simple" : "sidebar"} />
          </button>
        </div>
        <Link className="rail__new" to="/new" title="Add a course">
          <Icon name="plus" />
          <span className="rail__label">New course</span>
        </Link>
        <div className="rail__scroll">
          <div className="rail__group">
            <p className="rail__heading">Your courses</p>
            {jobs && jobs.length === 0 && <p className="rail__heading" style={{ textTransform: "none" }}>None yet</p>}
            {jobs?.map((j) => <CourseItem key={j.job_id} job={j} />)}
          </div>
          {runs && runs.length > 0 && (
            <div className="rail__group">
              <p className="rail__heading">Compiled runs</p>
              {runs.map((r) => <RunItem key={r.name} run={r} />)}
            </div>
          )}
        </div>
      </aside>
      {mobileOpen && <div className="rail-scrim" onClick={() => setMobileOpen(false)} />}
      <div className="shell__view">
        <Outlet context={{ openRail: () => setMobileOpen(true) }} />
      </div>
    </div>
  );
}

/** The standard view header: crumb, title, right-hand tools. */
export function ViewHead({ crumb, title, tools, onOpenRail }: {
  crumb?: ReactNode; title: string; tools?: ReactNode; onOpenRail?: () => void;
}) {
  return (
    <header className="view-head">
      <button className="rail-toggle-mobile" type="button" aria-label="Open navigation" onClick={onOpenRail}>
        <Icon name="list" />
      </button>
      {crumb && <span className="crumb">{crumb}</span>}
      <span className="view-title">{title}</span>
      <span className="grow" />
      {tools}
    </header>
  );
}
