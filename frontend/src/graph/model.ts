// The compiled course graph, shaped for the map: one unit per video (the prototype's
// "unit"), prerequisite depth, the evidence quotes behind concepts and links.
import type { CourseGraphResponse, GraphConcept, GraphEdge, GraphMention, GraphSegment } from "../api";

// the prototype's categorical unit colours (tokens.css --ch-1 .. --ch-6)
export const UNIT_HEX = ["#63c7c0", "#7fa9e0", "#b58bd6", "#d9a441", "#79c97f", "#e08a6e"];
export const HIDDEN_HEX = "#74909b";       // used but never taught: no unit of its own

export interface MapConcept {
  id: string;
  label: string;
  aliases: string[];
  unit: number;                  // 1-based video position of the teaching segment; 0 = never taught
  taught: boolean;
  depth: number;                 // longest prerequisite chain above it
  prereqs: string[];
  dependents: string[];
  linked: boolean;               // has at least one link
  teaching?: GraphSegment;
  evidence?: GraphMention;       // the mention that teaches it, or the first use
  taughtAt: number | null;       // seconds into the teaching video (v1.1), else the segment start
  definition: string;
  mentions: number;
  importance: number;
}

export interface MapUnit {
  id: number;
  title: string;
  videoId: string;
}

export interface CourseMap {
  title: string;
  units: MapUnit[];
  concepts: MapConcept[];
  byId: Record<string, MapConcept>;
  edges: GraphEdge[];
  edgeBetween: (prereq: string, target: string) => GraphEdge | undefined;
  mention: (id: string | null | undefined) => GraphMention | undefined;
  segment: (id: string | null | undefined) => GraphSegment | undefined;
  videoOf: (seg: GraphSegment) => MapUnit | undefined;
  counts: { concepts: number; links: number; enforced: number; soft: number; hidden: number; unlinked: number };
}

/** The concept id merge.exact_name gives a name. */
export function slug(name: string): string {
  return name.toLowerCase().trim().replace(/ /g, "_");
}

export function unitHex(unit: number): string {
  return unit > 0 ? UNIT_HEX[(unit - 1) % UNIT_HEX.length] : HIDDEN_HEX;
}

export function buildMap(r: CourseGraphResponse): CourseMap {
  const g = r.graph;
  const units: MapUnit[] = [...g.videos].sort((a, b) => a.position - b.position)
    .map((v, i) => ({ id: i + 1, title: v.title, videoId: v.id }));
  const unitOfVideo = new Map(units.map((u) => [u.videoId, u]));
  const segments = new Map(g.segments.map((s) => [s.id, s]));
  const mentions = new Map(r.mentions.map((m) => [m.id, m]));
  const edges = g.edges.filter((e) => e.status !== "rejected");
  const edgeKey = new Map(edges.map((e) => [`${e.prereq}>${e.target}`, e]));

  const prereqs = new Map<string, string[]>(), dependents = new Map<string, string[]>();
  for (const e of edges) {
    (prereqs.get(e.target) ?? prereqs.set(e.target, []).get(e.target)!).push(e.prereq);
    (dependents.get(e.prereq) ?? dependents.set(e.prereq, []).get(e.prereq)!).push(e.target);
  }

  // longest prerequisite chain, by topological order (calibrate leaves no cycles; any
  // left over are tolerated and simply stay at depth 0)
  const depth = new Map<string, number>();
  const indeg = new Map(g.concepts.map((c) => [c.id, (prereqs.get(c.id) ?? []).length]));
  const queue = g.concepts.filter((c) => indeg.get(c.id) === 0).map((c) => c.id);
  queue.forEach((id) => depth.set(id, 0));
  while (queue.length) {
    const id = queue.shift()!;
    for (const d of dependents.get(id) ?? []) {
      depth.set(d, Math.max(depth.get(d) ?? 0, (depth.get(id) ?? 0) + 1));
      indeg.set(d, (indeg.get(d) ?? 1) - 1);
      if (indeg.get(d) === 0) queue.push(d);
    }
  }

  // evidence: the mention that teaches it, else its first use. v1.1 mentions carry a
  // canonical name that merge may have folded into an alias, so every name and alias of
  // the concept is a key.
  const byName = new Map<string, GraphMention[]>();
  for (const m of r.mentions) {
    for (const key of new Set([slug(m.concept_name), slug(m.canonical ?? m.concept_name)])) {
      (byName.get(key) ?? byName.set(key, []).get(key)!).push(m);
    }
  }

  const concepts: MapConcept[] = g.concepts.map((c: GraphConcept) => {
    const teaching = c.teaching_segment_id ? segments.get(c.teaching_segment_id) : undefined;
    const own = [c.name, ...c.aliases].flatMap((n) => byName.get(slug(n)) ?? []);
    const evidence = own.find((m) => m.role === "teach" && m.segment_id === c.teaching_segment_id)
      ?? own.find((m) => m.role === "teach") ?? own[0];
    const p = prereqs.get(c.id) ?? [], d = dependents.get(c.id) ?? [];
    return {
      id: c.id,
      label: c.name.charAt(0).toUpperCase() + c.name.slice(1),
      aliases: c.aliases,
      unit: teaching ? unitOfVideo.get(teaching.video_id)?.id ?? 0 : 0,
      taught: c.taught,
      depth: depth.get(c.id) ?? 0,
      prereqs: p,
      dependents: d,
      linked: p.length + d.length > 0,
      teaching,
      evidence,
      taughtAt: c.taught_at ?? (teaching ? teaching.start : null),
      definition: c.definition ?? "",
      mentions: c.mention_count ?? own.length,
      importance: c.importance ?? 1,
    };
  });
  const byId = Object.fromEntries(concepts.map((c) => [c.id, c]));

  return {
    title: r.title,
    units,
    concepts,
    byId,
    edges,
    edgeBetween: (a, b) => edgeKey.get(`${a}>${b}`),
    mention: (id) => (id ? mentions.get(id) : undefined),
    segment: (id) => (id ? segments.get(id) : undefined),
    videoOf: (seg) => unitOfVideo.get(seg.video_id),
    counts: {
      concepts: concepts.length,
      links: edges.length,
      enforced: edges.filter((e) => e.status === "enforced").length,
      soft: edges.filter((e) => e.status === "soft").length,
      hidden: concepts.filter((c) => !c.taught).length,
      unlinked: concepts.filter((c) => !c.linked).length,
    },
  };
}

/** Is the prerequisite taught before the concept it unlocks (video, then time)? */
export function taughtFirst(map: CourseMap, prereq: MapConcept, target: MapConcept): boolean | null {
  if (!prereq.teaching || !target.teaching) return null;
  const a = map.videoOf(prereq.teaching)?.id ?? 0, b = map.videoOf(target.teaching)?.id ?? 0;
  return a < b || (a === b && prereq.teaching.start <= target.teaching.start);
}
