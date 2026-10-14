// Add a course (prototype screen 05): paste a playlist, see what YouTube says about it,
// then open the existing course or queue a compile.
import { FormEvent, useState } from "react";
import { Link, useNavigate, useOutletContext } from "react-router-dom";
import { api, PlaylistPreview } from "../api";
import { duration, mins, plural } from "../format";
import { ViewHead } from "../components/Shell";
import { Dialog, Icon, Notice } from "../components/ui";

const MIN_PER_LECTURE_HOUR = [10, 15];      // compile time on the lab GPU, from the prototype

export function AddCourse() {
  const { openRail } = useOutletContext<{ openRail: () => void }>();
  const navigate = useNavigate();
  const [url, setUrl] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [checking, setChecking] = useState(false);
  const [preview, setPreview] = useState<PlaylistPreview | null>(null);
  const [confirming, setConfirming] = useState(false);
  const [queueing, setQueueing] = useState(false);

  async function check(e: FormEvent) {
    e.preventDefault();
    const val = url.trim();
    setPreview(null);
    if (!val) return setError("Paste a playlist URL to continue.");
    if (!val.includes("list=") && !/^[A-Za-z0-9_-]{12,}$/.test(val) && !val.endsWith(".json"))
      return setError("That is not a playlist link. It should contain list=.");
    setError(null);
    setChecking(true);
    try {
      const p = await api.preview(val);
      setPreview(p);
      if (!p.existing_job) setConfirming(true);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setChecking(false);
    }
  }

  async function queue() {
    setQueueing(true);
    try {
      const job = await api.submit(url.trim());
      navigate(`/compile/${job.job_id}`);
    } catch (err) {
      setConfirming(false);
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setQueueing(false);
    }
  }

  const hours = preview ? preview.duration_s / 3600 : 0;
  const existing = preview?.existing_job;

  return (
    <>
      <ViewHead title="Add a course" onOpenRail={openRail} />
      <div className="view-body"><main id="main" className="newc">
        <h1>Add a course</h1>
        <p>Paste a YouTube playlist of English computing lectures. If someone has submitted it before,
          the compiled course is already cached and you start straight away. If not, it is compiled
          once on the lab GPU and you get a status page you can leave and come back to.</p>
        <form onSubmit={check} noValidate>
          <div className="field">
            <label htmlFor="nc-url">Playlist URL</label>
            <div className="newc__row">
              <input className="input" id="nc-url" name="playlist_url" type="url" inputMode="url"
                autoComplete="url" spellCheck={false} placeholder="youtube.com/playlist?list=…"
                aria-describedby="nc-hint nc-err" aria-invalid={error ? true : undefined}
                value={url} onChange={(e) => { setUrl(e.target.value); setError(null); }} />
              <button className="btn btn--primary" type="submit" disabled={checking}>
                {checking ? <><Icon name="circle-notch" /> Checking</> : "Check The Playlist"}
              </button>
            </div>
            <p className="hint" id="nc-hint">Captions are used where the publisher provides them; speech
              recognition covers the rest. Nothing is copied: the course links to timestamps on the
              original videos.</p>
            {error && <p className="err" id="nc-err"><Icon name="warning-circle" /><span>{error}</span></p>}
          </div>
        </form>

        {preview && existing && (
          <div className="cached">
            <div className="cached__head">
              <Icon name="lightning" fill />
              <strong>{existing.status === "ready" ? "Already compiled. You can start now."
                : "This playlist is already compiling."}</strong>
            </div>
            <p><strong>{preview.title}</strong> · {plural(preview.videos, "video")} · {mins(preview.duration_s / 60)}
              {preview.channel && ` · ${preview.channel}`}</p>
            <div className="acts">
              <Link className="btn btn--primary btn--sm" to={`/compile/${existing.job_id}`}>
                {existing.status === "ready" ? "See The Compile Report" : "Follow The Compile"}
              </Link>
            </div>
          </div>
        )}

        {preview && !existing && !confirming && (
          <div className="cached">
            <div className="cached__head"><Icon name="youtube-logo" /><strong>{preview.title}</strong></div>
            <p>{preview.channel} · {plural(preview.videos, "video")} · {mins(preview.duration_s / 60)} ·{" "}
              {preview.with_captions} with publisher captions</p>
            <div className="acts">
              <button className="btn btn--primary btn--sm" type="button" onClick={() => setConfirming(true)}>
                Queue The Compile</button>
            </div>
          </div>
        )}

        <div className="newc__limits">
          <h2>What works well, and what does not yet</h2>
          <ul>
            <li><Icon name="check" />English lectures on computing topics, from one instructor</li>
            <li><Icon name="check" />Courses under Creative Commons, such as MIT OpenCourseWare, or shared with the creator’s permission</li>
            <li><Icon name="x" />Code-mixed Urdu or Hindi speech, and playlists with several instructors</li>
            <li><Icon name="x" />Concepts shown only on screen and never said aloud</li>
          </ul>
        </div>
      </main></div>

      {confirming && preview && (
        <Dialog title="This course has not been compiled yet" onClose={() => setConfirming(false)}>
          <p className="muted" style={{ marginTop: "var(--s-3)", fontSize: "var(--t-sm)" }}>
            We found <strong style={{ color: "var(--fg-0)" }}>{plural(preview.videos, "video")}</strong> totalling{" "}
            <strong style={{ color: "var(--fg-0)" }}>{duration(preview.duration_s)}</strong>
            {preview.channel && <> from <strong style={{ color: "var(--fg-0)" }}>{preview.channel}</strong></>}.
            Compiling runs once per course on the lab GPU, at roughly {MIN_PER_LECTURE_HOUR[0]} to{" "}
            {MIN_PER_LECTURE_HOUR[1]} minutes per lecture hour, so expect about{" "}
            {mins(Math.max(1, hours * MIN_PER_LECTURE_HOUR[0]))} to {mins(Math.max(1, hours * MIN_PER_LECTURE_HOUR[1]))}.
            {preview.skipped > 0 && ` ${plural(preview.skipped, "video")} in the playlist ${preview.skipped === 1 ? "is" : "are"} private or deleted and will be skipped.`}
          </p>
          <div style={{ marginTop: "var(--s-5)" }}>
            <Notice tone="info" icon="clock" title="You do not have to wait here">
              You get a status page straight away. Once it is compiled, the course is cached and anyone
              who submits the same playlist starts immediately.
            </Notice>
          </div>
          <div className="q__actions" style={{ marginTop: "var(--s-2)" }}>
            <button className="btn btn--primary" type="button" data-autofocus onClick={queue} disabled={queueing}>
              {queueing ? "Queueing" : "Queue The Compile"}</button>
            <button className="btn btn--ghost" type="button" onClick={() => setConfirming(false)}>Cancel</button>
          </div>
        </Dialog>
      )}
    </>
  );
}
