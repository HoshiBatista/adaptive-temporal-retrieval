import { useQuery } from "@tanstack/react-query";
import { motion } from "motion/react";

import { Card, Skeleton, Tip } from "@/components/ui/primitives";
import { api } from "@/lib/api";
import type { ResearchMetric } from "@/lib/types";
import { cn, fmt } from "@/lib/utils";

const DOMAIN_TITLES: Record<string, string> = {
  university: "University",
  terms_of_service: "Terms of Service",
  law: "Law",
};
const ARMS = [
  { key: "zero_shot", label: "Без дообучения", cls: "fill-ink-faint", dot: "bg-ink-faint" },
  { key: "fine_tuned", label: "Дообученный гибрид", cls: "fill-accent", dot: "bg-accent" },
  { key: "var_ce", label: "VAR-CE", cls: "fill-change", dot: "bg-change" },
] as const;
const LATENCY_LABELS: Record<string, string> = {
  fast: "Быстрый путь",
  var_ce: "VAR-CE",
  family_router: "Роутер по семьям",
  density_rule: "Правило плотности",
  full_ce: "Полный CE",
};

export function ResearchPage() {
  const research = useQuery({ queryKey: ["research"], queryFn: api.research, staleTime: Infinity });
  const data = research.data;
  return (
    <div className="mx-auto w-full max-w-7xl px-4 pb-24 pt-10 sm:px-6 sm:pt-16">
      <p className="mb-3 text-xs font-semibold uppercase tracking-[0.2em] text-accent">Результаты диплома</p>
      <h1 className="max-w-3xl font-display text-4xl font-semibold leading-[1.05] tracking-tight sm:text-5xl">
        Что показали эксперименты
      </h1>
      <p className="mt-4 max-w-2xl text-ink-soft">
        Числа читаются из закоммиченных агрегатов в <code className="font-mono text-sm">experiments/results/</code>.
        Карточки показывают результаты валидации и переноса из указанных источников.
        Итоговое сравнение FC завершено; эти карточки не являются его тестовыми метриками.
      </p>

      {!data ? (
        <div className="mt-10 grid gap-4 md:grid-cols-3">
          {Array.from({ length: 6 }, (_, i) => (
            <Skeleton key={i} className="h-36" />
          ))}
        </div>
      ) : (
        <>
          <div className="mt-10 grid gap-4 md:grid-cols-2 lg:grid-cols-3">
            {data.metrics.map((m, i) => (
              <Kpi key={m.key} metric={m} index={i} />
            ))}
          </div>
          <div className="mt-6 grid gap-4 lg:grid-cols-2">
            <Card className="p-6">
              <h3 className="font-display text-xl font-semibold">Перенос на новые домены</h3>
              <p className="mt-1 text-sm text-ink-soft">nDCG@10, модели обучены только на Company Policies</p>
              <TransferChart transfer={data.transfer} />
            </Card>
            <Card className="p-6">
              <h3 className="font-display text-xl font-semibold">Задержка полного запроса</h3>
              <p className="mt-1 text-sm text-ink-soft">RTX 5060 Ti, один запрос за раз; полоса — p50, отметка — p95</p>
              <LatencyChart latency={data.latency_ms} />
            </Card>
          </div>
        </>
      )}
    </div>
  );
}

function Kpi({ metric, index }: { metric: ResearchMetric; index: number }) {
  const value = metric.value;
  const negative = value !== null && value < 0 && metric.unit === "";
  return (
    <motion.div initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: index * 0.06 }}>
      <Card className="h-full p-5">
        <div className="text-sm text-ink-soft">{metric.label}</div>
        <div
          className={cn(
            "mt-3 font-display text-4xl font-semibold tabular-nums tracking-tight",
            negative ? "text-change" : "text-ink",
          )}
        >
          {value === null
            ? "—"
            : metric.unit
              ? `${fmt.ms(value)} ${metric.unit}`
              : metric.key.endsWith("ndcg")
                ? fmt.score(value)
                : fmt.delta(value)}
        </div>
        {metric.interval && (
          <div className="mt-1 font-mono text-xs text-ink-faint">
            ДИ [{fmt.delta(metric.interval[0])}; {fmt.delta(metric.interval[1])}]
          </div>
        )}
        <div className="mt-3 truncate font-mono text-[11px] text-ink-faint" title={metric.source}>
          {metric.source}
        </div>
      </Card>
    </motion.div>
  );
}

function TransferChart({ transfer }: { transfer: Record<string, Record<string, number>> }) {
  const domains = Object.keys(DOMAIN_TITLES).filter((d) => transfer[d]);
  const max = Math.max(0.01, ...domains.flatMap((d) => Object.values(transfer[d] ?? {})));
  const width = 520;
  const height = 220;
  const group = width / Math.max(domains.length, 1);
  const bar = Math.min(34, (group - 40) / ARMS.length);
  return (
    <div className="mt-5">
      <svg viewBox={`0 0 ${width} ${height + 28}`} className="w-full" role="img" aria-label="nDCG@10 по доменам переноса">
        {[0.25, 0.5, 0.75, 1].map((t) => (
          <line key={t} x1={0} x2={width} y1={height * (1 - t)} y2={height * (1 - t)} className="stroke-line" strokeDasharray="3 4" />
        ))}
        {domains.map((d, gi) =>
          ARMS.map((arm, ai) => {
            const v = transfer[d]?.[arm.key];
            if (v === undefined) return null;
            const h = (v / max) * (height - 8);
            const x = gi * group + (group - bar * ARMS.length - 4 * (ARMS.length - 1)) / 2 + ai * (bar + 4);
            return (
              <Tip key={`${d}-${arm.key}`} content={`${DOMAIN_TITLES[d]} · ${arm.label}: ${fmt.score(v)}`}>
                <motion.rect
                  x={x}
                  width={bar}
                  rx={4}
                  initial={{ y: height, height: 0 }}
                  animate={{ y: height - h, height: h }}
                  transition={{ delay: 0.1 + gi * 0.08 + ai * 0.04, duration: 0.5, ease: "easeOut" }}
                  className={arm.cls}
                />
              </Tip>
            );
          }),
        )}
        {domains.map((d, gi) => (
          <text key={d} x={gi * group + group / 2} y={height + 20} textAnchor="middle" className="fill-ink-soft text-[12px]">
            {DOMAIN_TITLES[d]}
          </text>
        ))}
      </svg>
      <Legend items={ARMS.map((a) => [a.label, a.dot])} />
    </div>
  );
}

function LatencyChart({ latency }: { latency: Record<string, Record<string, number>> }) {
  const rows = Object.entries(latency).sort((a, b) => (a[1].p50_ms ?? 0) - (b[1].p50_ms ?? 0));
  const max = Math.max(1, ...rows.map(([, r]) => r.p95_ms ?? 0));
  return (
    <div className="mt-5 grid gap-3">
      {rows.map(([method, r], i) => {
        const p50 = r.p50_ms ?? 0;
        const p95 = r.p95_ms ?? 0;
        return (
          <div key={method} className="grid grid-cols-[9rem_1fr_5.5rem] items-center gap-3 text-sm">
            <span className="truncate text-ink-soft">{LATENCY_LABELS[method] ?? method}</span>
            <div className="relative h-5 rounded-full bg-paper-2">
              <motion.div
                initial={{ width: 0 }}
                animate={{ width: `${(p50 / max) * 100}%` }}
                transition={{ delay: i * 0.06, duration: 0.5 }}
                className={cn("h-full rounded-full", method === "full_ce" ? "bg-change" : method === "fast" ? "bg-ink-faint" : "bg-accent")}
              />
              <div className="absolute top-[-3px] h-[26px] w-[2px] rounded bg-ink" style={{ left: `${(p95 / max) * 100}%` }} />
            </div>
            <span className="text-right font-mono text-xs text-ink-soft">
              {fmt.ms(p50)} / {fmt.ms(p95)} мс
            </span>
          </div>
        );
      })}
    </div>
  );
}

function Legend({ items }: { items: [string, string][] }) {
  return (
    <div className="mt-3 flex flex-wrap gap-4 text-xs text-ink-soft">
      {items.map(([label, dot]) => (
        <span key={label} className="inline-flex items-center gap-1.5">
          <span className={cn("size-2.5 rounded-sm", dot)} />
          {label}
        </span>
      ))}
    </div>
  );
}
