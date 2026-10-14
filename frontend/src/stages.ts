// What each compile stage is, for the compile screen. Keyed by the plug that runs, so
// the card says what really happens (dev plugs and lab plugs read differently).

export interface StageInfo {
  title: string;
  tool: string;
  idle: string;
}

const BY_STEP: Record<string, StageInfo> = {
  ingest: {
    title: "Read the playlist",
    tool: "YouTube Data API v3",
    idle: "List every video in playlist order with its title and length. Private and deleted videos are skipped.",
  },
  transcribe: {
    title: "Transcribe",
    tool: "Publisher captions first, then Whisper on the lab GPU (local Whisper small if the lab is off)",
    idle: "Use the English caption track where there is one, then fix near-miss spellings of the course's own terms.",
  },
  segment: {
    title: "Segment",
    tool: "all-MiniLM-L6-v2 sentence embeddings, cut where neighbouring windows differ",
    idle: "Find topic boundaries where similarity between neighbouring sentence windows drops, then cut at sentence ends.",
  },
  extract: {
    title: "Extract concepts",
    tool: "Qwen3-8B on the lab GPU, JSON per segment",
    idle: "Read each segment and return every concept it mentions, with the exact words and the time.",
  },
  label_roles: {
    title: "Label roles",
    tool: "Cue words first, then Qwen3-8B",
    idle: "Decide for each mention whether the segment teaches, uses, reviews or promises the concept.",
  },
  merge: {
    title: "Merge duplicates",
    tool: "One concept per distinct name",
    idle: "Collapse mentions of the same concept, and note where each concept is taught.",
  },
  edges: {
    title: "Link prerequisites",
    tool: "Evidence: the segment that teaches B uses A",
    idle: "Propose an edge A to B whenever the segment that teaches B relies on A without explaining it.",
  },
  calibrate: {
    title: "Clean",
    tool: "Cycle breaking and the trust rule",
    idle: "Break cycles at the weakest link, then mark confident links as rules for the planner.",
  },
};

const BY_PLUG: Record<string, Partial<StageInfo>> = {
  "ingest.fixture": { tool: "Fixture playlist file (development)" },
  "transcribe.fixture": { tool: "Timed text stored in the fixture (development)" },
  "segment.per_chunk": { tool: "One segment per transcript chunk (development)" },
  "extract.vocabulary": { tool: "Fixed vocabulary from the config (development)" },
  "label_roles.cue_words": { tool: "Cue words only (development)" },
};

export function stageInfo(plug: string): StageInfo {
  const step = plug.split(".")[0];
  const base = BY_STEP[step] ?? { title: plug, tool: plug, idle: "" };
  return { ...base, ...BY_PLUG[plug] };
}
