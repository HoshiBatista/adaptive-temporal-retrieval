import { describe, expect, it } from "vitest";
import { diffWords } from "./diff";

describe("revision comparison", () => {
  it.each([
    ["", ""],
    ["same text", "same text"],
    ["a\n\nb", "a b"],
    ["휴가 15일", "휴가 20일"],
    ["В 2020 году — 15 дней", "В 2021 году — 20 дней"],
    ["old", ""],
    ["", "new"],
  ])("preserves both full texts: %s → %s", (before, after) => {
    const parts = diffWords(before, after);
    expect(
      parts
        .filter((p) => p.kind !== "added")
        .map((p) => p.text)
        .join(""),
    ).toBe(before);
    expect(
      parts
        .filter((p) => p.kind !== "removed")
        .map((p) => p.text)
        .join(""),
    ).toBe(after);
  });
  it("highlights changed numbers without treating them as validity labels", () => {
    const parts = diffWords("rule 15 days", "rule 20 days");
    expect(
      parts.some(
        (p) => p.kind === "added" && p.numeric && p.text.includes("20"),
      ),
    ).toBe(true);
    expect(
      parts.some((p) => p.kind === "removed" && p.text.includes("15")),
    ).toBe(true);
  });
});
