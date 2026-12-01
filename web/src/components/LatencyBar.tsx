import { motion } from "motion/react";

import { Tip } from "@/components/ui/primitives";
import { cn, fmt, STAGE_LABELS } from "@/lib/utils";

const COLORS: Record<string, string> = {
  lexical: "bg-ink-faint",
  query_encoding: "bg-accent/60",
  dense_and_fusion: "bg-accent",
  version_families: "bg-good",
  cross_encoder: "bg-change",
};

export function LatencyBar({ timings, cePairs }: { timings: Record<string, number>; cePairs: number }) {
  const entries = Object.entries(timings);
  const total = entries.reduce((sum, [, ms]) => sum + ms, 0) || 1;
  return (
    <div>
      <div className="mb-2 flex items-baseline justify-between text-xs text-ink-soft">
        <span className="font-medium uppercase tracking-[0.14em] text-ink-faint">Время по этапам</span>
        <span className="font-mono">
          {fmt.ms(total)} мс · CE: {cePairs} {cePairs === 1 ? "пара" : "пар"}
        </span>
      </div>
      <div className="flex h-3 w-full gap-[2px] overflow-hidden rounded-full bg-paper-2">
        {entries.map(([stage, ms], i) => (
          <Tip key={stage} content={`${STAGE_LABELS[stage] ?? stage}: ${fmt.ms(ms)} мс`}>
            <motion.div
              initial={{ scaleX: 0 }}
              animate={{ scaleX: 1 }}
              transition={{ delay: i * 0.06, duration: 0.4, ease: "easeOut" }}
              style={{ width: `${Math.max((ms / total) * 100, 1.5)}%`, originX: 0 }}
              className={cn("h-full first:rounded-l-full last:rounded-r-full", COLORS[stage] ?? "bg-ink-soft")}
            />
          </Tip>
        ))}
      </div>
      <div className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-[11px] text-ink-soft">
        {entries.map(([stage, ms]) => (
          <span key={stage} className="inline-flex items-center gap-1.5">
            <span className={cn("size-2 rounded-full", COLORS[stage] ?? "bg-ink-soft")} />
            {STAGE_LABELS[stage] ?? stage}
            <span className="font-mono text-ink-faint">{fmt.ms(ms)}</span>
          </span>
        ))}
      </div>
    </div>
  );
}
