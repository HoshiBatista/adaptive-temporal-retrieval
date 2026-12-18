import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { BookOpen, CornerDownLeft, Loader2, Search, Sparkles } from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { type FormEvent, useEffect, useMemo, useRef, useState } from "react";

import { FamilyDialog } from "@/components/FamilyDialog";
import { LatencyBar } from "@/components/LatencyBar";
import { ResultCard } from "@/components/ResultCard";
import { Button } from "@/components/ui/button";
import { Dialog } from "@/components/ui/dialog";
import { Badge, Card, Kbd, Skeleton, Tip } from "@/components/ui/primitives";
import { api, ApiError } from "@/lib/api";
import type { DomainInfo, Example, Method, SearchRequest } from "@/lib/types";
import { cn, fmt, METHOD_INFO } from "@/lib/utils";

const DEFAULT_METHODS: Method[] = ["fast", "var_ce"];

export function SearchPage({ domains }: { domains: DomainInfo[] }) {
  const [domain, setDomain] = useState(domains[0]?.name ?? "");
  const info = domains.find((d) => d.name === domain);
  const [methods, setMethods] = useState<Method[]>(DEFAULT_METHODS);
  const [text, setText] = useState("");
  const [example, setExample] = useState<Example | null>(null);
  const [request, setRequest] = useState<SearchRequest | null>(null);
  const [hovered, setHovered] = useState<number | null>(null);
  const [family, setFamily] = useState<number | null>(null);
  const [examplesOpen, setExamplesOpen] = useState(false);
  const input = useRef<HTMLTextAreaElement>(null);

  const available = useMemo(() => new Set(info?.methods ?? []), [info]);
  const active = methods.filter((m) => available.has(m));

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        input.current?.focus();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const examples = useQuery({
    queryKey: ["examples", domain],
    queryFn: () => api.examples(domain),
    enabled: Boolean(domain),
    staleTime: Infinity,
  });

  const search = useQuery({
    queryKey: ["search", request],
    queryFn: ({ signal }) => api.search(request!, signal),
    enabled: request !== null,
    placeholderData: keepPreviousData,
    staleTime: Infinity,
    retry: false,
  });

  const submit = (e?: FormEvent) => {
    e?.preventDefault();
    const query = text.trim();
    if (!query || active.length === 0) return;
    setRequest({
      query,
      domain,
      methods: active,
      k: 10,
      query_id: example && example.query === query ? example.query_id : null,
    });
  };

  const pick = (ex: Example) => {
    setExample(ex);
    setText(ex.query);
    setExamplesOpen(false);
    setRequest({ query: ex.query, domain, methods: active, k: 10, query_id: ex.query_id });
  };

  const toggle = (m: Method) =>
    setMethods((prev) => (prev.includes(m) ? prev.filter((x) => x !== m) : [...prev, m]));

  const data = search.data;
  const error = search.error instanceof ApiError ? search.error : null;

  return (
    <div className="mx-auto w-full max-w-7xl px-4 pb-24 sm:px-6">
      <section className="pb-8 pt-10 sm:pt-16">
        <motion.div initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }}>
          <p className="mb-3 text-xs font-semibold uppercase tracking-[0.2em] text-accent">
            Поиск по версионированной базе знаний
          </p>
          <h1 className="max-w-3xl font-display text-4xl font-semibold leading-[1.05] tracking-tight sm:text-6xl">
            Найдите не похожую, а <span className="italic text-change">действующую</span> редакцию
          </h1>
          <p className="mt-4 max-w-2xl text-base leading-relaxed text-ink-soft">
            Сравните быстрый путь и переранжирование внутри семей версий на тех же моделях, что
            измерены в дипломе. Для валидационных вопросов видна правильная редакция и nDCG@10.
          </p>
        </motion.div>

        <Card className="mt-8 p-2 shadow-[0_20px_60px_-30px_rgba(20,27,43,0.35)]">
          <form onSubmit={submit}>
            <div className="flex items-start gap-3 px-3 pt-3">
              <Search className="mt-1 size-5 shrink-0 text-ink-faint" />
              <textarea
                ref={input}
                rows={2}
                lang="ko"
                value={text}
                onChange={(e) => setText(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey) {
                    e.preventDefault();
                    submit();
                  }
                }}
                maxLength={500}
                placeholder="Вопрос на корейском, например: 2022년 6월 기준 연차 휴가는 며칠인가요?"
                className="korean min-h-14 w-full resize-none bg-transparent text-lg leading-snug outline-none placeholder:text-ink-faint"
                aria-label="Поисковый запрос"
              />
              <Kbd className="mt-1.5 hidden sm:inline">⌘K</Kbd>
            </div>
            <div className="mt-2 flex flex-wrap items-center gap-2 border-t border-line px-2 pb-1 pt-3">
              <div className="flex rounded-xl bg-paper-2 p-1" role="radiogroup" aria-label="Домен">
                {domains.map((d) => (
                  <button
                    key={d.name}
                    type="button"
                    role="radio"
                    aria-checked={d.name === domain}
                    onClick={() => {
                      setDomain(d.name);
                      setExample(null);
                    }}
                    className={cn(
                      "rounded-lg px-3 py-1.5 text-xs font-medium transition",
                      d.name === domain ? "bg-card text-ink shadow-sm" : "text-ink-soft hover:text-ink",
                    )}
                  >
                    {d.title}
                  </button>
                ))}
              </div>
              <div className="flex flex-wrap gap-1.5" aria-label="Методы">
                {(Object.keys(METHOD_INFO) as Method[]).map((m) => {
                  const on = methods.includes(m) && available.has(m);
                  return (
                    <Tip key={m} content={available.has(m) ? METHOD_INFO[m].hint : "Недоступно: модель не загружена"}>
                      <button
                        type="button"
                        aria-pressed={on}
                        disabled={!available.has(m)}
                        onClick={() => toggle(m)}
                        className={cn(
                          "rounded-lg border px-2.5 py-1.5 text-xs font-medium transition disabled:cursor-not-allowed disabled:opacity-40",
                          on ? "border-accent bg-accent-soft text-accent" : "border-line text-ink-soft hover:border-ink-faint",
                        )}
                      >
                        {METHOD_INFO[m].label}
                      </button>
                    </Tip>
                  );
                })}
              </div>
              <div className="ml-auto flex items-center gap-2">
                <Button type="button" variant="ghost" size="sm" onClick={() => setExamplesOpen(true)}>
                  <BookOpen /> Примеры
                </Button>
                <Button type="submit" variant="primary" disabled={!text.trim() || active.length === 0 || search.isFetching}>
                  {search.isFetching ? <Loader2 className="animate-spin" /> : <CornerDownLeft />}
                  Найти
                </Button>
              </div>
            </div>
          </form>
        </Card>
      </section>

      {error && (
        <Card className="mb-6 border-change/40 bg-change-soft/40 p-4 text-sm">
          <b className="text-change">Ошибка {error.status || ""}.</b> {error.message}
          {error.requestId && <span className="ml-2 font-mono text-xs text-ink-faint">id {error.requestId}</span>}
        </Card>
      )}

      {!data && search.isFetching && <ResultsSkeleton columns={Math.max(active.length, 1)} />}

      {!data && !search.isFetching && !error && <EmptyState onExamples={() => setExamplesOpen(true)} />}

      <AnimatePresence mode="wait">
        {data && (
          <motion.section
            key={`${data.domain}:${data.query}`}
            initial={{ opacity: 0 }}
            animate={{ opacity: search.isFetching ? 0.55 : 1 }}
            exit={{ opacity: 0 }}
          >
            <Card className="mb-5 grid gap-5 p-5 lg:grid-cols-[1fr_auto]">
              <LatencyBar timings={data.timings_ms} cePairs={data.ce_pairs} />
              <div className="flex flex-wrap items-center gap-2 lg:justify-end">
                {data.gold ? (
                  data.results.map((r) => (
                    <Tip key={r.method} content="nDCG@10 по разметке бенчмарка (валидация)">
                      <div className="rounded-xl border border-line px-3 py-2 text-center">
                        <div className="text-[10px] uppercase tracking-wider text-ink-faint">{METHOD_INFO[r.method].short}</div>
                        <div className="font-display text-xl font-semibold tabular-nums">
                          {r.metrics ? fmt.score(r.metrics.ndcg_at_10 ?? 0) : "—"}
                        </div>
                      </div>
                    </Tip>
                  ))
                ) : (
                  <Badge>
                    <Sparkles className="size-3" /> свободный запрос: разметки нет
                  </Badge>
                )}
              </div>
            </Card>

            <div
              className="grid gap-4"
              style={{ gridTemplateColumns: `repeat(${data.results.length}, minmax(0, 1fr))` }}
            >
              {data.results.map((result) => (
                <div key={result.method} className="min-w-0">
                  <div className="mb-3 flex items-baseline justify-between px-1">
                    <h3 className="font-display text-lg font-semibold">{METHOD_INFO[result.method].label}</h3>
                    <span className="text-[11px] text-ink-faint">{METHOD_INFO[result.method].hint}</span>
                    {data.routing?.[result.method] && (
                      <span className="text-[11px] text-ink-faint">
                        Выбран {data.routing?.[result.method]?.deep ? "глубокий" : "быстрый"} путь
                        {" · "}{data.routing?.[result.method]?.required_ce_pairs} CE-пар для метода
                      </span>
                    )}
                  </div>
                  <div className="grid gap-2.5">
                    {result.items.map((item) => (
                      <ResultCard
                        key={item.doc_id}
                        item={item}
                        passage={data.passages[String(item.doc_id)]}
                        compare={result.method !== "fast" && result.method !== "lexical"}
                        highlighted={hovered === item.doc_id}
                        onHover={setHovered}
                        onFamily={setFamily}
                      />
                    ))}
                  </div>
                </div>
              ))}
            </div>
            <FamilyDialog data={data} familyId={family} onClose={() => setFamily(null)} />
          </motion.section>
        )}
      </AnimatePresence>

      <Dialog
        open={examplesOpen}
        onOpenChange={setExamplesOpen}
        title="Вопросы с разметкой"
        description="Только валидационная выборка Company Policies и домены переноса; тестовая выборка в сервис не загружается."
      >
        <ExampleList examples={examples.data} loading={examples.isLoading} onPick={pick} />
      </Dialog>
    </div>
  );
}

function ExampleList({
  examples,
  loading,
  onPick,
}: {
  examples: Example[] | undefined;
  loading: boolean;
  onPick: (e: Example) => void;
}) {
  if (loading || !examples) return <Skeleton className="h-64" />;
  const groups = Object.entries(
    examples.reduce<Record<string, Example[]>>((acc, e) => {
      (acc[e.category] ??= []).push(e);
      return acc;
    }, {}),
  );
  return (
    <div className="grid gap-6 md:grid-cols-2">
      {groups.map(([category, items]) => (
        <div key={category}>
          <h4 className="mb-2 text-xs font-semibold uppercase tracking-wider text-ink-faint">{category}</h4>
          <div className="grid gap-1.5">
            {items.map((e) => (
              <button
                key={e.query_id}
                type="button"
                onClick={() => onPick(e)}
                lang="ko"
                className="korean rounded-xl border border-line bg-paper px-3 py-2 text-left text-sm leading-snug transition hover:border-accent hover:bg-accent-soft/50"
              >
                {e.query}
              </button>
            ))}
          </div>
        </div>
      ))}
    </div>
  );
}

function ResultsSkeleton({ columns }: { columns: number }) {
  return (
    <div className="grid gap-4" style={{ gridTemplateColumns: `repeat(${columns}, minmax(0, 1fr))` }}>
      {Array.from({ length: columns }, (_, c) => (
        <div key={c} className="grid gap-2.5">
          {Array.from({ length: 5 }, (_, i) => (
            <Skeleton key={i} className="h-28" />
          ))}
        </div>
      ))}
    </div>
  );
}

function EmptyState({ onExamples }: { onExamples: () => void }) {
  const steps = [
    ["1", "Kiwi-BM25 и дообученный E5", "находят 300 кандидатов и сливаются через RRF"],
    ["2", "Семьи версий", "почти одинаковые фрагменты группируются по триграммам (τ = 0,5)"],
    ["3", "VAR-CE", "кросс-энкодер переставляет только членов семей, затронувших top-10"],
  ];
  return (
    <div className="grid gap-4 md:grid-cols-3">
      {steps.map(([n, title, text], i) => (
        <motion.div key={n} initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.1 + i * 0.08 }}>
          <Card className="h-full p-5">
            <div className="mb-3 font-display text-3xl font-semibold text-accent">{n}</div>
            <h3 className="font-semibold">{title}</h3>
            <p className="mt-1 text-sm text-ink-soft">{text}</p>
          </Card>
        </motion.div>
      ))}
      <div className="md:col-span-3">
        <Button variant="outline" onClick={onExamples}>
          <BookOpen /> Выбрать вопрос с разметкой
        </Button>
      </div>
    </div>
  );
}
