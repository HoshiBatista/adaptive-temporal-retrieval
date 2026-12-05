import { expect, it, vi } from "vitest";
vi.mock("diff", () => ({ diffWordsWithSpace: () => undefined }));
import { diffWords } from "./diff";

it("keeps both complete revisions when the interactive diff times out", () => {
  const parts = diffWords("old rule 15", "new rule 20");
  expect(parts.filter((p) => p.kind !== "added").map((p) => p.text).join("")).toBe("old rule 15");
  expect(parts.filter((p) => p.kind !== "removed").map((p) => p.text).join("")).toBe("new rule 20");
  expect(parts.some((p) => p.kind === "same")).toBe(false);
});
