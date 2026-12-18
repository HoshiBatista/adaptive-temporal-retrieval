// Wire types mirror service/schemas.py and service/kb/schemas.py (JSON dates are strings).
export type Method = "lexical" | "fast" | "var_ce" | "global_fused" | "full_ce" | "adaptive" | "margin_rule" | "random_route";
export interface Health {
  status: "loading" | "ready" | "failed";
  stage: string;
  version: string;
  models: Record<string, string>;
}
export interface DomainInfo {
  name: string;
  title: string;
  passages: number;
  queries: number;
  methods: Method[];
}
export interface Example {
  query_id: number;
  query: string;
  category: string;
  partition: string;
  gold_count: number;
}
export interface SearchRequest {
  query: string;
  domain: string;
  methods: Method[];
  k: number;
  query_id?: number | null;
}
export interface ResultItem {
  doc_id: number;
  rank: number;
  fast_rank: number | null;
  family_id: number | null;
  ce_score: number | null;
  gold: boolean | null;
}
export interface Passage {
  doc_id: number;
  text: string;
  title: string | null;
  inserted: string | null;
}
export interface SearchResponse {
  query: string;
  domain: string;
  results: {
    method: Method;
    items: ResultItem[];
    metrics: Record<string, number> | null;
  }[];
  passages: Record<string, Passage>;
  families: { family_id: number; members: number[]; scored: boolean }[];
  timings_ms: Record<string, number>;
  ce_pairs: number;
  gold: number[] | null;
  routing?: Record<string, { deep: boolean; score: number; threshold: number; policy_sha256: string; required_ce_pairs: number }>;
}
export interface ResearchMetric {
  key: string;
  label: string;
  value: number | null;
  interval: [number, number] | null;
  unit: string;
  source: string;
}
export interface ResearchSummary {
  metrics: ResearchMetric[];
  latency_ms: Record<string, Record<string, number>>;
  transfer: Record<string, Record<string, number>>;
}
export type TemporalStatus = "valid" | "not_yet_valid" | "expired" | "unknown";
export interface KbVersion {
  id: number;
  number: number;
  valid_from: string | null;
  valid_until: string | null;
  effective_until: string | null;
  published_at: string | null;
  ingested_at: string;
  note: string | null;
  status_today: TemporalStatus;
  passages: { id: number; ordinal: number; text: string }[] | null;
}
export interface KbDocument {
  id: number;
  title: string;
  created_at: string;
  versions: KbVersion[];
}
export interface KbEvent {
  id: number;
  answer_id: number;
  document_id: number;
  new_version_id: number;
  changed_passage_ids: number[];
  status: "review_required" | "reviewed";
  reason: string;
  created_at: string;
  reviewed_at: string | null;
}
export interface RevisionIn {
  text: string;
  valid_from?: string | null;
  valid_until?: string | null;
  published_at?: string | null;
  note?: string | null;
}
export interface VersionCreated {
  document: KbDocument;
  version: KbVersion;
  change_impact: KbEvent[];
}
export interface KbHit {
  passage_id: number;
  text: string;
  score: number;
  document_id: number;
  title: string;
  version_id: number;
  version_number: number;
  versions_total: number;
  valid_from: string | null;
  effective_until: string | null;
  status: TemporalStatus;
}
export interface KbSearchIn {
  query: string;
  as_of?: string | null;
  k?: number;
  include_unknown?: boolean;
}
export interface KbSearchOut {
  query: string;
  as_of: string;
  retrieval: "lexical" | "hybrid";
  hits: KbHit[];
}
export interface KbAnswerSummary {
  id: number;
  question: string;
  as_of: string | null;
  created_at: string;
  status: "ok" | "review_required";
  citations: number;
}
export interface AnswerIn {
  question: string;
  as_of?: string | null;
  answer_text?: string | null;
  passage_ids: number[];
}
export interface KbAnswer extends Omit<KbAnswerSummary, "citations"> {
  answer_text: string | null;
  citations: {
    passage_id: number;
    document_id: number;
    title: string;
    version_id: number;
    version_number: number;
    text: string;
    changed_since: boolean;
  }[];
  events: KbEvent[];
}
