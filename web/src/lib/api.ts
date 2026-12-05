import type {
  AnswerIn,
  DomainInfo,
  Example,
  Health,
  KbAnswer,
  KbAnswerSummary,
  KbDocument,
  KbSearchIn,
  KbSearchOut,
  Passage,
  ResearchSummary,
  RevisionIn,
  SearchRequest,
  SearchResponse,
  VersionCreated,
} from "./types";

export class ApiError extends Error {
  constructor(
    message: string,
    public readonly status: number,
    public readonly requestId: string | null = null,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

async function request<T>(
  path: string,
  body?: unknown,
  signal?: AbortSignal,
): Promise<T> {
  const response = await fetch(`/api${path}`, {
    method: body === undefined ? "GET" : "POST",
    headers:
      body === undefined
        ? { Accept: "application/json" }
        : { Accept: "application/json", "Content-Type": "application/json" },
    ...(body === undefined ? {} : { body: JSON.stringify(body) }),
    signal,
  });
  // Proxies can return HTML; preserve the HTTP status without rendering their response.
  const payload: unknown = await response.json().catch(() => null);
  if (!response.ok) {
    const error =
      payload && typeof payload === "object" && "error" in payload
        ? payload.error
        : null;
    const detail =
      error && typeof error === "object"
        ? (error as Record<string, unknown>)
        : {};
    throw new ApiError(
      typeof detail.message === "string"
        ? detail.message
        : `HTTP ${response.status}`,
      response.status,
      typeof detail.request_id === "string"
        ? detail.request_id
        : response.headers.get("X-Request-ID"),
    );
  }
  if (payload === null)
    throw new ApiError("API вернул некорректный JSON", response.status);
  return payload as T;
}

export const api = {
  health: () => request<Health>("/health"),
  domains: () => request<DomainInfo[]>("/domains"),
  examples: (domain: string) =>
    request<Example[]>(`/domains/${encodeURIComponent(domain)}/examples`),
  passage: (domain: string, id: number) =>
    request<Passage>(`/domains/${encodeURIComponent(domain)}/passages/${id}`),
  search: (body: SearchRequest, signal?: AbortSignal) =>
    request<SearchResponse>("/search", body, signal),
  research: () => request<ResearchSummary>("/research"),
};
export const kb = {
  documents: () => request<KbDocument[]>("/kb/documents"),
  document: (id: number) => request<KbDocument>(`/kb/documents/${id}`),
  createDocument: (body: RevisionIn & { title: string }) =>
    request<VersionCreated>("/kb/documents", body),
  addVersion: (id: number, body: RevisionIn) =>
    request<VersionCreated>(`/kb/documents/${id}/versions`, body),
  search: (body: KbSearchIn) => request<KbSearchOut>("/kb/search", body),
  saveAnswer: (body: AnswerIn) => request<KbAnswer>("/kb/answers", body),
  answers: () => request<KbAnswerSummary[]>("/kb/answers"),
  answer: (id: number) => request<KbAnswer>(`/kb/answers/${id}`),
  review: (id: number) => request<KbAnswer>(`/kb/answers/${id}/review`, {}),
};
