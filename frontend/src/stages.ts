// What each compile stage is, for the compile screen. Keyed by the plug that runs, so
// the card says what really happens (dev plugs, fixture plugs and lab plugs read differently).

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
    tool: "Pauses, topic cues and target length, chosen by dynamic programming",
    idle: "Cut each lecture into teaching segments of about two and a half minutes at pauses and topic changes.",
  },
  chunk: {
    title: "Chunk",
    tool: "Timestamped lines, 250 words per chunk, two lines of overlap",
    idle: "Turn each segment into numbered, timestamped lines in chunks the model can read whole.",
  },
  extract: {
    title: "Extract concepts",
    tool: "Qwen3-8B on the lab GPU, one strict JSON reply per chunk",
    idle: "Read each chunk and return every concept with its canonical name, role, importance, exact quote and line.",
  },
  label_roles: {
    title: "Check roles",
    tool: "Phrase rules for review and forward, segment kinds",
    idle: "Correct the role where the words are unambiguous: last time, in the next video, recap segments.",
  },
  merge: {
    title: "Merge duplicates",
    tool: "Canonical names, stems, aliases, minimum support",
    idle: "Collapse spellings and plurals of one concept, drop one-off noise, and pick the segment that teaches it best.",
  },
  edges: {
    title: "Link prerequisites",
    tool: "Evidence: the segment teaching B uses A, A taught earlier",
    idle: "Propose A to B only with evidence and in course order, score it, then prune implied and excess links.",
  },
  calibrate: {
    title: "Clean",
    tool: "Cycle breaking, the trust rule, segment titles",
    idle: "Break any cycle at the weakest link, mark confident links as rules for the planner, name the segments.",
  },
  layout: {
    title: "Lay out the map",
    tool: "One group per video in course order, rows capped",
    idle: "Place every concept in its video's row so the map reads top to bottom like the course.",
  },
  report: {
    title: "Report",
    tool: "Counts that say whether the graph is clean",
    idle: "Count singletons, isolated nodes, hidden concepts and duplicates, and point at every decision log.",
  },
};

const BY_PLUG: Record<string, Partial<StageInfo>> = {
  "ingest.fixture": { tool: "Fixture playlist file (offline)" },
  "transcribe.fixture": { tool: "Recorded transcripts (offline)" },
  "segment.per_chunk": { tool: "One segment per transcript chunk (development)" },
  "segment.embedding_drop": { tool: "all-MiniLM-L6-v2 sentence embeddings, cut where neighbouring windows differ" },
  "extract.vocabulary": { tool: "Fixed vocabulary from the config (development)" },
  "label_roles.cue_words": { tool: "Cue words only (development)" },
  "label_roles.llm": { tool: "Second opinion from Qwen3-8B" },
  "merge.exact_name": { tool: "One concept per distinct name (v1 rule, for comparison)" },
  "edges.cooccurrence": { tool: "Co-occurrence (v1 rule, for comparison)" },
};

export function stageInfo(plug: string): StageInfo {
  const step = plug.split(".")[0];
  const base = BY_STEP[step] ?? { title: plug, tool: plug, idle: "" };
  return { ...base, ...BY_PLUG[plug] };
}
