import { ArrowDown, ArrowUp, Check, Layers } from "lucide-react";
import { motion } from "motion/react";
import { useState } from "react";

import { Badge, Tip } from "@/components/ui/primitives";
import type { Passage, ResultItem } from "@/lib/types";
import { cn, fmt } from "@/lib/utils";

export function RankShift({ item, compare }: { item: ResultItem; compare: boolean }) {
  if (!compare || item.fast_rank === null) return null;
  const shift = item.fast_rank - item.rank;
  if (shift === 0) return <span className="font-mono text-[11px] text-ink-faint">=</span>;
  const up = shift > 0;
  return (
    <Tip content={`В быстром пути: позиция ${item.fast_rank}`}>
      <span
        className={cn(
          "inline-flex items-center gap-0.5 font-mono text-[11px] font-medium",
          up ? "text-good" : "text-change",
        )}
      >
        {up ? <ArrowUp className="size-3" /> : <ArrowDown className="size-3" />}
        {Math.abs(shift)}
      </span>
    </Tip>
  );
}

export function ResultCard({
  item,
  passage,
  compare,
  highlighted,
  onHover,
  onFamily,
}: {
  item: ResultItem;
  passage: Passage | undefined;
  compare: boolean;
  highlighted: boolean;
  onHover: (docId: number | null) => void;
  onFamily: (familyId: number) => void;
}) {
  const [open, setOpen] = useState(false);
  return (
    <motion.article
      layout
      initial={{ opacity: 0, y: 6 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.25, delay: Math.min(item.rank * 0.025, 0.3) }}
      onMouseEnter={() => onHover(item.doc_id)}
      onMouseLeave={() => onHover(null)}
      className={cn(
        "group relative rounded-xl border bg-card p-3.5 transition-colors",
        highlighted ? "border-accent ring-2 ring-accent/20" : "border-line hover:border-ink-faint/50",
        item.gold && "bg-good-soft/40",
      )}
    >
      <div className="mb-1.5 flex items-center gap-2">
        <span className="font-display text-lg font-semibold leading-none text-ink-faint tabular-nums">
          {item.rank}
        </span>
        <RankShift item={item} compare={compare} />
        <div className="ml-auto flex items-center gap-1.5">
          {item.family_id !== null && (
            <button
              type="button"
              onClick={() => onFamily(item.family_id!)}
              className={cn(
                `fam-${((item.family_id - 1) % 8) + 1}`,
                "inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[11px] font-medium transition hover:brightness-95",
              )}
              style={{
                borderColor: "color-mix(in srgb, var(--fam) 45%, transparent)",
                color: "var(--fam)",
                background: "color-mix(in srgb, var(--fam) 10%, transparent)",
              }}
            >
              <Layers className="size-3" />
              Семья {item.family_id}
            </button>
          )}
          {item.gold && (
            <Badge tone="good">
              <Check className="size-3" /> верный
            </Badge>
          )}
        </div>
      </div>
      {passage?.title && (
        <h4 className="korean mb-1 line-clamp-1 text-[13px] font-semibold text-ink">{passage.title}</h4>
      )}
      <p
        lang="ko"
        className={cn("korean text-[13px] leading-relaxed text-ink-soft", !open && "line-clamp-3")}
      >
        {passage?.text ?? "…"}
      </p>
      <div className="mt-2 flex items-center justify-between text-[11px] text-ink-faint">
        <span className="font-mono">
          #{item.doc_id}
          {item.ce_score !== null && <> · CE {fmt.score(item.ce_score)}</>}
        </span>
        <button
          type="button"
          onClick={() => setOpen((v) => !v)}
          className="opacity-0 transition group-hover:opacity-100 hover:text-ink focus-visible:opacity-100"
        >
          {open ? "Свернуть" : "Полностью"}
        </button>
      </div>
    </motion.article>
  );
}
