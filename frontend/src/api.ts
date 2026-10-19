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

export interface GraphVideo { id: string; title: string; position: number; duration_s: number }
export interface GraphSegment { id: string; video_id: string; start: number; end: number; text: string; kind: string }
export interface GraphConcept {
  id: string; name: string; aliases: string[]; definition: string; taught: boolean;
  teaching_segment_id: string | null;
}
export interface GraphEdge {
  prereq: string; target: string; probability: number; evidence_mention_id: string | null;
  status: "proposed" | "soft" | "enforced" | "rejected";
}
export interface GraphMention {
  id: string; segment_id: string; concept_name: string; quote: string; time: number;
  role: "teach" | "use" | "review" | "forward" | null; confidence: number;
}
export interface CourseGraphResponse {
  course_id: number;
  title: string;
  meta: Job["meta"];
  graph: { course_id: string; playlist_id: string; videos: GraphVideo[]; segments: GraphSegment[];
           concepts: GraphConcept[]; edges: GraphEdge[] };
  mentions: GraphMention[];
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
};
