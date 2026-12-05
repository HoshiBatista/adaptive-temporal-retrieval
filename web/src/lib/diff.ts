import { diffWordsWithSpace } from "diff";

export interface DiffPart {
  text: string;
  kind: "same" | "added" | "removed";
  numeric: boolean;
}

export function diffWords(before: string, after: string): DiffPart[] {
  // Bound interactive work for long, unrelated revisions. An aborted diff still shows
  // the complete old/new text; it never silently treats changed content as unchanged.
  const changes = diffWordsWithSpace(before, after, { timeout: 50 });
  const parts = changes ?? [
    { value: before, removed: true, added: false },
    { value: after, removed: false, added: true },
  ];
  return parts
    .filter((p) => p.value.length > 0)
    .map((p) => ({
      text: p.value,
      kind: p.added ? "added" : p.removed ? "removed" : "same",
      numeric: /\p{N}/u.test(p.value),
    }));
}
