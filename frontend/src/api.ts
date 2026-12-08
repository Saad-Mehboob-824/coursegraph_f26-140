// The backend API (FastAPI). The Vite dev server proxies /api to it.
const BASE = "/api";

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(BASE + path, {
      headers: { "Content-Type": "application/json" },
      ...init,
    });
  } catch {
    throw new ApiError(0, "The CourseGraph API is not reachable. Is uvicorn running?");
  }
  const body = await res.json().catch(() => ({}));
  if (!res.ok) {
    const detail = typeof body.detail === "string" ? body.detail : `HTTP ${res.status}`;
    throw new ApiError(res.status, detail);
  }
  return body as T;
}

export type JobStatus = "queued" | "running" | "waiting_for_gpu" | "ready" | "failed";

export interface JobSummary {
  job_id: number;
  status: JobStatus;
  title: string;
  playlist_id: string | null;
  progress: number;
  stage: string | null;
}

export interface PlaylistPreview {
  playlist_id: string;
  title: string;
  channel: string;
  videos: number;
  duration_s: number;
  with_captions: number;
  skipped: number;
  items: { id: string; title: string; duration_s: number }[];
  existing_job: JobSummary | null;
}

export interface StageEvent {
  index: number;
  total: number;
  name: string;
  status: "running" | "done" | "failed";
  seconds: number;
  done: number;
  of: number;
  detail: string;
  log: string[];
}

export interface Job extends JobSummary {
  error: string | null;
  meta: Partial<Omit<PlaylistPreview, "items" | "existing_job">>;
  config: string;
  pipeline: string[];
  stages: StageEvent[];
  attempts: number;
  graph_summary: { videos: number; segments: number; concepts: number; edges: number; hidden: number } | null;
  created_at: string;
  finished_at: string | null;
  retry_at: string | null;
}

export interface GraphVideo { id: string; title: string; position: number; duration_s: number; source?: string; url?: string }
export interface GraphSegment {
  id: string; video_id: string; start: number; end: number; text: string; kind: string;
  index?: number; title?: string; cut_reason?: string;
}
export interface GraphConcept {
  id: string; name: string; aliases: string[]; definition: string; taught: boolean;
  teaching_segment_id: string | null;
  kind?: string; importance?: number; mention_count?: number; segment_count?: number; teach_count?: number;
  unit?: number; video_id?: string | null; taught_at?: number | null;
}
export interface GraphEdge {
  prereq: string; target: string; probability: number; evidence_mention_id: string | null;
  status: "proposed" | "soft" | "enforced" | "rejected";
  kind?: "prerequisite" | "external"; support?: number; reason?: string;
}
export interface GraphMention {
  id: string; segment_id: string; concept_name: string; quote: string; time: number;
  role: "teach" | "use" | "review" | "forward" | null; confidence: number;
  canonical?: string; definition?: string; importance?: number;
}
export interface CourseGraphResponse {
  course_id: number | string;
  title: string;
  meta: Job["meta"];
  graph: { course_id: string; playlist_id: string; title?: string; videos: GraphVideo[]; segments: GraphSegment[];
           concepts: GraphConcept[]; edges: GraphEdge[]; stats?: Record<string, number> };
  mentions: GraphMention[];
}

// ---- v1.1: the layout the pipeline computed, chapters for the player, the run report ----

export interface LayoutNode { id: string; x: number; y: number; group: number; row: number; col: number; r: number; depth: number }
export interface LayoutGroup {
  id: number; title: string; video_id: string | null; x: number; y: number; w: number; h: number;
  node_ids: string[]; collapsed: boolean;
}
export interface LayoutView { id: string; title: string; node_ids: string[]; groups: number[] }
export interface Layout {
  nodes: LayoutNode[]; groups: LayoutGroup[]; views: LayoutView[]; width: number; height: number;
  params: Record<string, number>;
}
export interface ChapterConcept { id: string; name: string; at: number | null; importance: number }
export interface ChapterSegment {
  id: string; start: number; end: number; kind: string; title: string; index: number; concepts: ChapterConcept[];
}
export interface Chapter { video: GraphVideo; segments: ChapterSegment[] }
export interface RunReport { course: string; summary: Record<string, number | string[] | Record<string, number>>; warnings: string[] }
export interface CourseBundle extends CourseGraphResponse {
  layout: Layout | null;
  report: RunReport | null;
  chapters: Chapter[];
}
export interface RunSummary { name: string; title: string; videos: number; concepts: number; edges: number; has_layout: boolean }

/** A course id in a URL is a compile job id ("12") or a run folder ("run:neso"). */
export function courseLabel(id: string): string {
  return id.startsWith("run:") ? id.slice(4) : id;
}

export const api = {
  preview: (url: string) => call<PlaylistPreview>(`/playlists/preview?url=${encodeURIComponent(url)}`),
  submit: (playlist: string) =>
    call<{ job_id: number; status: JobStatus; cached: boolean }>("/courses", {
      method: "POST",
      body: JSON.stringify({ playlist }),
    }),
  jobs: () => call<JobSummary[]>("/jobs"),
  job: (id: number | string) => call<Job>(`/jobs/${id}`),
  retry: (id: number | string) => call<JobSummary>(`/jobs/${id}/retry`, { method: "POST" }),
  courseGraph: (id: number | string) => call<CourseGraphResponse>(`/courses/${id}/graph`),
  runs: () => call<RunSummary[]>("/runs"),
  course: (id: string) => id.startsWith("run:")
    ? call<CourseBundle>(`/runs/${encodeURIComponent(id.slice(4))}`)
    : call<CourseBundle>(`/courses/${id}/course`),
};
