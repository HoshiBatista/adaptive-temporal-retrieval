import { Check } from "lucide-react";

import { Dialog } from "@/components/ui/dialog";
import { Badge } from "@/components/ui/primitives";
import { diffWords } from "@/lib/diff";
import type { SearchResponse } from "@/lib/types";
import { cn, METHOD_INFO } from "@/lib/utils";

export function FamilyDialog({
  data,
  familyId,
  onClose,
}: {
  data: SearchResponse;
  familyId: number | null;
  onClose: () => void;
}) {
  const family = data.families.find((f) => f.family_id === familyId);
  const gold = new Set(data.gold ?? []);
  const members = family?.members ?? [];
  const base = members[0] !== undefined ? data.passages[String(members[0])] : undefined;
  const rankIn = (method: string, doc: number) =>
    data.results.find((r) => r.method === method)?.items.find((i) => i.doc_id === doc)?.rank;

  return (
    <Dialog
      open={family !== undefined}
      onOpenChange={(open) => !open && onClose()}
      title={`Семья версий ${familyId ?? ""}`}
      description={
        family?.scored
          ? "Семья затрагивает top-10, поэтому VAR-CE переупорядочил её членов кросс-энкодером. Изменения показаны относительно первой редакции в быстром пути."
          : "Семья найдена среди кандидатов, но не затрагивает top-10 и VAR-CE её не трогал."
      }
    >
      <div className="grid gap-4">
        {members.map((doc, index) => {
          const passage = data.passages[String(doc)];
          if (!passage) return null;
          const parts = index === 0 || !base ? null : diffWords(base.text, passage.text);
          return (
            <section
              key={doc}
              className={cn(
                "rounded-2xl border p-4",
                gold.has(doc) ? "border-good/50 bg-good-soft/40" : "border-line bg-paper",
              )}
            >
              <header className="mb-2 flex flex-wrap items-center gap-2">
                <span className="font-mono text-xs text-ink-faint">#{doc}</span>
                {index === 0 && <Badge>база сравнения</Badge>}
                {gold.has(doc) && (
                  <Badge tone="good">
                    <Check className="size-3" /> верная редакция
                  </Badge>
                )}
                <div className="ml-auto flex gap-1.5">
                  {data.results.map((r) => {
                    const rank = rankIn(r.method, doc);
                    return (
                      <Badge key={r.method} tone={r.method === "var_ce" ? "accent" : "neutral"}>
                        {METHOD_INFO[r.method].short}: {rank ?? "—"}
                      </Badge>
                    );
                  })}
                </div>
              </header>
              {passage.title && <h4 className="korean mb-1 text-sm font-semibold">{passage.title}</h4>}
              <p lang="ko" className="korean text-sm leading-7 text-ink-soft">
                {parts
                  ? parts.map((p, i) =>
                      p.kind === "same" ? (
                        <span key={i}>{p.text}</span>
                      ) : p.kind === "added" ? (
                        <ins
                          key={i}
                          className={cn(
                            "rounded px-0.5 no-underline",
                            p.numeric ? "bg-change-soft font-semibold text-change" : "bg-accent-soft text-ink",
                          )}
                        >
                          {p.text}
                        </ins>
                      ) : (
                        <del key={i} className="text-ink-faint/70">
                          {p.text}
                        </del>
                      ),
                    )
                  : passage.text}
              </p>
            </section>
          );
        })}
      </div>
    </Dialog>
  );
}
