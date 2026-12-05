import { afterEach, describe, expect, it, vi } from "vitest";
import { api, ApiError, kb } from "./api";

const mockFetch = (response: Response) =>
  vi.stubGlobal("fetch", vi.fn().mockResolvedValue(response));
afterEach(() => vi.unstubAllGlobals());

describe("HTTP wire contract", () => {
  it("keeps numeric query id zero and passes cancellation to search", async () => {
    mockFetch(Response.json({ results: [] }));
    const signal = new AbortController().signal;
    const body = {
      query: "policy",
      domain: "company_policies",
      methods: ["fast" as const],
      k: 10,
      query_id: 0,
    };
    await api.search(body, signal);
    expect(fetch).toHaveBeenCalledWith(
      "/api/search",
      expect.objectContaining({
        method: "POST",
        body: JSON.stringify(body),
        signal,
        headers: expect.objectContaining({
          "Content-Type": "application/json",
        }),
      }),
    );
  });
  it("encodes domain path segments and makes a read-only request", async () => {
    mockFetch(Response.json([]));
    await api.examples("a/b ?");
    expect(fetch).toHaveBeenCalledWith(
      "/api/domains/a%2Fb%20%3F/examples",
      expect.objectContaining({ method: "GET" }),
    );
  });
  it("preserves unknown applicability instead of inventing an effective date", async () => {
    mockFetch(Response.json({}));
    const body = {
      title: "Synthetic",
      text: "Unknown effective date",
      valid_from: null,
    };
    await kb.createDocument(body);
    expect(fetch).toHaveBeenCalledWith(
      "/api/kb/documents",
      expect.objectContaining({ body: JSON.stringify(body) }),
    );
  });
  it("keeps historical questions and citation IDs in saved answers", async () => {
    mockFetch(Response.json({}));
    const body = {
      question: "Old rule?",
      as_of: "2020-01-01",
      passage_ids: [1, 2],
      answer_text: null,
    };
    await kb.saveAnswer(body);
    expect(fetch).toHaveBeenCalledWith(
      "/api/kb/answers",
      expect.objectContaining({ body: JSON.stringify(body) }),
    );
  });
  it("sends review as a POST to the existing endpoint", async () => {
    mockFetch(Response.json({}));
    await kb.review(7);
    expect(fetch).toHaveBeenCalledWith(
      "/api/kb/answers/7/review",
      expect.objectContaining({ method: "POST" }),
    );
  });
  it("exposes server validation errors and request identity", async () => {
    mockFetch(
      Response.json(
        {
          error: {
            code: "validation_error",
            message: "Invalid input",
            request_id: "trace-1",
          },
        },
        { status: 422 },
      ),
    );
    await expect(api.domains()).rejects.toMatchObject({
      name: "ApiError",
      message: "Invalid input",
      status: 422,
      requestId: "trace-1",
    });
  });
  it("handles non-JSON proxy failures without presenting HTML", async () => {
    mockFetch(
      new Response("<h1>Bad gateway</h1>", {
        status: 502,
        headers: { "X-Request-ID": "proxy-1" },
      }),
    );
    await expect(api.health()).rejects.toMatchObject({
      message: "HTTP 502",
      status: 502,
      requestId: "proxy-1",
    });
  });
  it("rejects malformed success payloads", async () => {
    mockFetch(new Response("invalid", { status: 200 }));
    await expect(api.research()).rejects.toBeInstanceOf(ApiError);
  });
  it("propagates cancellation instead of converting it into a server error", async () => {
    const error = new DOMException("Cancelled", "AbortError");
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(error));
    await expect(api.health()).rejects.toBe(error);
  });
});
