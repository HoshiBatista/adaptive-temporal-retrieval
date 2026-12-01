import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { AlertTriangle, CalendarClock, Check, FilePlus2, GitCompare, Plus, Save, Search } from "lucide-react";
import { motion } from "motion/react";
import { type FormEvent, type ReactNode, useMemo, useState } from "react";

import { Button } from "@/components/ui/button";
import { Dialog } from "@/components/ui/dialog";
import { Badge, Card, Skeleton } from "@/components/ui/primitives";
import { ApiError, kb } from "@/lib/api";
import { diffWords } from "@/lib/diff";
import type { KbAnswerSummary, KbHit, KbVersion, TemporalStatus } from "@/lib/types";
import { cn } from "@/lib/utils";

const STATUS: Record<TemporalStatus, { label: string; tone: "good" | "neutral" | "change" | "accent" }> = {
  valid: { label: "действует", tone: "good" },
  expired: { label: "утратила силу", tone: "neutral" },
  not_yet_valid: { label: "ещё не вступила", tone: "accent" },
  unknown: { label: "дата неизвестна", tone: "change" },
};

const field =
  "w-full rounded-xl border border-line bg-paper px-3 py-2 text-sm outline-none transition focus:border-accent focus:ring-2 focus:ring-accent/20";

const day = (iso: string | null) =>
  iso ? new Date(`${iso}T00:00:00`).toLocaleDateString("ru-RU", { dateStyle: "medium" }) : "—";

function StatusBadge({ status }: { status: TemporalStatus }) {
  return <Badge tone={STATUS[status].tone}>{STATUS[status].label}</Badge>;
}

function errorText(error: unknown) {
  return error instanceof ApiError ? error.message : error ? String(error) : null;
}

export function KnowledgePage() {
  const client = useQueryClient();
  const documents = useQuery({ queryKey: ["kb", "documents"], queryFn: kb.documents });
  const answers = useQuery({ queryKey: ["kb", "answers"], queryFn: kb.answers });
  const [selected, setSelected] = useState<number | null>(null);
  const [creating, setCreating] = useState(false);
  const refresh = () => client.invalidateQueries({ queryKey: ["kb"] });
  const current = selected ?? documents.data?.[0]?.id ?? null;

  return (
    <div className="mx-auto w-full max-w-7xl px-4 pb-24 pt-10 sm:px-6 sm:pt-14">
      <p className="mb-3 text-xs font-semibold uppercase tracking-[0.2em] text-accent">Версионированная база знаний</p>
      <div className="flex flex-wrap items-end justify-between gap-4">
        <h1 className="max-w-3xl font-display text-4xl font-semibold leading-[1.05] tracking-tight sm:text-5xl">
          Ваши документы, их редакции и ответы «на дату»
        </h1>
        <Button onClick={() => setCreating(true)}>
          <FilePlus2 /> Новый документ
        </Button>
      </div>
      <p className="mt-4 max-w-3xl text-ink-soft">
        Редакция действует на интервале [вступление; следующая редакция). Ответ, процитировавший изменившийся
        фрагмент, получает пометку «нужна проверка» — это сигнал перепроверить, а не утверждение, что ответ неверен.
        Вопросы о прошлом остаются историческими.
      </p>

      <div className="mt-8 grid gap-6 lg:grid-cols-[18rem_1fr]">
        <Card className="h-fit p-2">
          {documents.isLoading ? (
            <Skeleton className="h-40" />
          ) : documents.data?.length ? (
            documents.data.map((d) => (
              <button
                key={d.id}
                type="button"
                onClick={() => setSelected(d.id)}
                className={cn(
                  "flex w-full items-center justify-between gap-2 rounded-xl px-3 py-2.5 text-left text-sm transition",
                  d.id === current ? "bg-accent-soft text-ink" : "hover:bg-paper-2",
                )}
              >
                <span className="truncate font-medium">{d.title}</span>
                <span className="shrink-0 font-mono text-xs text-ink-faint">{d.versions.length} ред.</span>
              </button>
            ))
          ) : (
            <p className="p-4 text-sm text-ink-soft">Документов пока нет. Добавьте первый с датой вступления в силу.</p>
          )}
        </Card>
        {current !== null ? <DocumentView id={current} onChanged={refresh} /> : <div />}
      </div>

      <div className="mt-10 grid gap-6 lg:grid-cols-[1fr_24rem]">
        <AsOfSearch onSaved={refresh} />
        <AnswersPanel answers={answers.data} onChanged={refresh} />
      </div>

      <RevisionDialog
        open={creating}
        onOpenChange={setCreating}
        withTitle
        onSubmit={async (body) => {
          const out = await kb.createDocument({ ...body, title: body.title ?? "" });
          setSelected(out.document.id);
          refresh();
        }}
      />
    </div>
  );
}

function DocumentView({ id, onChanged }: { id: number; onChanged: () => void }) {
  const doc = useQuery({ queryKey: ["kb", "document", id], queryFn: () => kb.document(id) });
  const [adding, setAdding] = useState(false);
  const [compare, setCompare] = useState<number | null>(null);
  const [impact, setImpact] = useState<string | null>(null);
  if (!doc.data) return <Skeleton className="h-72" />;
  const versions = doc.data.versions;
  return (
    <Card className="p-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h2 className="font-display text-2xl font-semibold">{doc.data.title}</h2>
        <Button variant="outline" size="sm" onClick={() => setAdding(true)}>
          <Plus /> Новая редакция
        </Button>
      </div>
      {impact && (
        <div className="mt-4 flex items-start gap-2 rounded-xl bg-change-soft/60 px-4 py-3 text-sm text-ink">
          <AlertTriangle className="mt-0.5 size-4 shrink-0 text-change" /> {impact}
        </div>
      )}
      <ol className="relative mt-6 border-l-2 border-line pl-6">
        {[...versions].reverse().map((v, i) => (
          <motion.li
            key={v.id}
            initial={{ opacity: 0, x: -6 }}
            animate={{ opacity: 1, x: 0 }}
            transition={{ delay: i * 0.05 }}
            className="relative mb-6 last:mb-0"
          >
            <span
              className={cn(
                "absolute -left-[33px] top-1 size-4 rounded-full border-4 border-card",
                v.status_today === "valid" ? "bg-good" : v.status_today === "unknown" ? "bg-change" : "bg-ink-faint",
              )}
            />
            <div className="flex flex-wrap items-center gap-2">
              <span className="font-semibold">Редакция {v.number}</span>
              <StatusBadge status={v.status_today} />
              <span className="inline-flex items-center gap-1 text-xs text-ink-soft">
                <CalendarClock className="size-3.5" /> {day(v.valid_from)} — {v.effective_until ? day(v.effective_until) : "по н. в."}
              </span>
              {v.number > 1 && (
                <Button variant="ghost" size="sm" className="ml-auto" onClick={() => setCompare(v.number)}>
                  <GitCompare /> Сравнить с {v.number - 1}
                </Button>
              )}
            </div>
            {v.note && <p className="mt-1 text-sm text-ink-soft">{v.note}</p>}
            <p className="mt-2 line-clamp-2 text-sm text-ink-faint">{v.passages?.map((p) => p.text).join(" ")}</p>
          </motion.li>
        ))}
      </ol>
      <RevisionDialog
        open={adding}
        onOpenChange={setAdding}
        onSubmit={async (body) => {
          const out = await kb.addVersion(id, body);
          const n = out.change_impact.length;
          setImpact(
            n
              ? `Нужна проверка ${n} сохранённ${n === 1 ? "ого ответа" : "ых ответов"}: процитированные фрагменты изменились.`
              : null,
          );
          onChanged();
        }}
      />
      <VersionDiff versions={versions} number={compare} onClose={() => setCompare(null)} />
    </Card>
  );
}

function VersionDiff({ versions, number, onClose }: { versions: KbVersion[]; number: number | null; onClose: () => void }) {
  const after = versions.find((v) => v.number === number);
  const before = versions.find((v) => number !== null && v.number === number - 1);
  const parts = useMemo(() => {
    const join = (v: KbVersion | undefined) => (v?.passages ?? []).map((p) => p.text).join("\n\n");
    return after && before ? diffWords(join(before), join(after)) : [];
  }, [after, before]);
  return (
    <Dialog
      open={number !== null}
      onOpenChange={(open) => !open && onClose()}
      title={`Редакция ${(number ?? 1) - 1} → ${number ?? ""}`}
      description={`${day(before?.valid_from ?? null)} → ${day(after?.valid_from ?? null)}`}
    >
      <p className="whitespace-pre-wrap text-sm leading-7 text-ink-soft">
        {parts.map((p, i) =>
          p.kind === "same" ? (
            <span key={i}>{p.text}</span>
          ) : p.kind === "added" ? (
            <ins key={i} className={cn("rounded px-0.5 no-underline", p.numeric ? "bg-change-soft font-semibold text-change" : "bg-accent-soft text-ink")}>
              {p.text}
            </ins>
          ) : (
            <del key={i} className="text-ink-faint/70">
              {p.text}
            </del>
          ),
        )}
      </p>
    </Dialog>
  );
}

type RevisionForm = { title?: string; text: string; valid_from: string | null; note: string | null };

function RevisionDialog({
  open,
  onOpenChange,
  onSubmit,
  withTitle = false,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  onSubmit: (body: RevisionForm) => Promise<void>;
  withTitle?: boolean;
}) {
  const [form, setForm] = useState<RevisionForm>({ title: "", text: "", valid_from: null, note: null });
  const mutation = useMutation({
    mutationFn: onSubmit,
    onSuccess: () => {
      setForm({ title: "", text: "", valid_from: null, note: null });
      onOpenChange(false);
    },
  });
  const submit = (e: FormEvent) => {
    e.preventDefault();
    mutation.mutate(form);
  };
  return (
    <Dialog
      open={open}
      onOpenChange={onOpenChange}
      title={withTitle ? "Новый документ" : "Новая редакция"}
      description="Дата вступления в силу — это время действия, а не дата загрузки. Если она неизвестна, оставьте поле пустым: редакция будет помечена как «дата неизвестна»."
      className="w-[min(760px,94vw)]"
    >
      <form onSubmit={submit} className="grid gap-4">
        {withTitle && (
          <Labeled label="Название">
            <input required maxLength={300} className={field} value={form.title} onChange={(e) => setForm({ ...form, title: e.target.value })} />
          </Labeled>
        )}
        <div className="grid gap-4 sm:grid-cols-2">
          <Labeled label="Вступает в силу">
            <input type="date" className={field} value={form.valid_from ?? ""} onChange={(e) => setForm({ ...form, valid_from: e.target.value || null })} />
          </Labeled>
          <Labeled label="Комментарий">
            <input maxLength={500} className={field} value={form.note ?? ""} onChange={(e) => setForm({ ...form, note: e.target.value || null })} />
          </Labeled>
        </div>
        <Labeled label="Текст (абзацы через пустую строку)">
          <textarea required rows={10} className={cn(field, "resize-y leading-relaxed")} value={form.text} onChange={(e) => setForm({ ...form, text: e.target.value })} />
        </Labeled>
        {mutation.error && <p className="text-sm text-change">{errorText(mutation.error)}</p>}
        <div className="flex justify-end">
          <Button type="submit" disabled={mutation.isPending}>
            <Save /> Сохранить
          </Button>
        </div>
      </form>
    </Dialog>
  );
}

function Labeled({ label, children }: { label: string; children: ReactNode }) {
  return (
    <label className="grid gap-1.5 text-sm">
      <span className="text-xs font-medium uppercase tracking-wider text-ink-faint">{label}</span>
      {children}
    </label>
  );
}

function AsOfSearch({ onSaved }: { onSaved: () => void }) {
  const [query, setQuery] = useState("");
  const [asOf, setAsOf] = useState<string>("");
  const [picked, setPicked] = useState<Set<number>>(new Set());
  const [answer, setAnswer] = useState("");
  const search = useMutation({ mutationFn: kb.search, onSuccess: () => setPicked(new Set()) });
  const save = useMutation({
    mutationFn: kb.saveAnswer,
    onSuccess: () => {
      setPicked(new Set());
      setAnswer("");
      onSaved();
    },
  });
  const run = (e: FormEvent) => {
    e.preventDefault();
    if (query.trim()) search.mutate({ query, as_of: asOf || null, k: 10 });
  };
  const toggle = (id: number) =>
    setPicked((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  const data = search.data;
  return (
    <Card className="p-6">
      <h2 className="font-display text-2xl font-semibold">Поиск на дату</h2>
      <form onSubmit={run} className="mt-4 flex flex-wrap gap-2">
        <div className="relative min-w-60 flex-1">
          <Search className="absolute left-3 top-2.5 size-4 text-ink-faint" />
          <input className={cn(field, "pl-9")} placeholder="Сколько дней отпуска положено?" value={query} onChange={(e) => setQuery(e.target.value)} maxLength={500} />
        </div>
        <input type="date" className={cn(field, "w-auto")} value={asOf} onChange={(e) => setAsOf(e.target.value)} aria-label="На дату" />
        <Button type="submit" disabled={!query.trim() || search.isPending}>
          Найти
        </Button>
      </form>
      {search.error && <p className="mt-3 text-sm text-change">{errorText(search.error)}</p>}
      {data && (
        <div className="mt-5">
          <p className="mb-3 text-xs text-ink-faint">
            На {day(data.as_of)} · {data.retrieval === "hybrid" ? "BM25 + E5" : "BM25"} · {data.hits.length} фрагм. Отметьте доказательства, чтобы сохранить ответ.
          </p>
          <div className="grid gap-2">
            {data.hits.map((h) => (
              <HitRow key={h.passage_id} hit={h} picked={picked.has(h.passage_id)} onToggle={() => toggle(h.passage_id)} />
            ))}
            {data.hits.length === 0 && <p className="text-sm text-ink-soft">На эту дату подходящих действующих редакций нет.</p>}
          </div>
          {picked.size > 0 && (
            <motion.div initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} className="mt-4 grid gap-2 rounded-2xl border border-line bg-paper p-4">
              <textarea rows={2} className={field} placeholder="Ответ (необязательно)" value={answer} onChange={(e) => setAnswer(e.target.value)} />
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs text-ink-soft">
                  {asOf ? `Исторический вопрос на ${day(asOf)}` : "Вопрос о текущем состоянии"} · цитат: {picked.size}
                </span>
                <Button
                  size="sm"
                  disabled={save.isPending}
                  onClick={() => save.mutate({ question: query, as_of: asOf || null, answer_text: answer || null, passage_ids: [...picked] })}
                >
                  <Save /> Сохранить ответ
                </Button>
              </div>
              {save.error && <p className="text-sm text-change">{errorText(save.error)}</p>}
            </motion.div>
          )}
        </div>
      )}
    </Card>
  );
}

function HitRow({ hit, picked, onToggle }: { hit: KbHit; picked: boolean; onToggle: () => void }) {
  return (
    <label
      className={cn(
        "flex cursor-pointer gap-3 rounded-xl border p-3 transition",
        picked ? "border-accent bg-accent-soft/40" : "border-line hover:border-ink-faint/60",
      )}
    >
      <input type="checkbox" checked={picked} onChange={onToggle} className="mt-1 accent-[var(--color-accent)]" />
      <div className="min-w-0">
        <div className="mb-1 flex flex-wrap items-center gap-2 text-xs">
          <span className="font-semibold text-ink">{hit.title}</span>
          <Badge>
            ред. {hit.version_number} из {hit.versions_total}
          </Badge>
          <StatusBadge status={hit.status} />
          <span className="text-ink-faint">
            {day(hit.valid_from)} — {hit.effective_until ? day(hit.effective_until) : "по н. в."}
          </span>
        </div>
        <p className="text-sm leading-relaxed text-ink-soft">{hit.text}</p>
      </div>
    </label>
  );
}

function AnswersPanel({
  answers,
  onChanged,
}: {
  answers: KbAnswerSummary[] | undefined;
  onChanged: () => void;
}) {
  const [open, setOpen] = useState<number | null>(null);
  const detail = useQuery({ queryKey: ["kb", "answer", open], queryFn: () => kb.answer(open!), enabled: open !== null });
  const review = useMutation({ mutationFn: kb.review, onSuccess: onChanged });
  const flagged = answers?.filter((a) => a.status === "review_required").length ?? 0;
  return (
    <Card className="h-fit p-6">
      <div className="flex items-center justify-between">
        <h2 className="font-display text-2xl font-semibold">Ответы</h2>
        {flagged > 0 && (
          <Badge tone="change">
            <AlertTriangle className="size-3" /> проверить: {flagged}
          </Badge>
        )}
      </div>
      <div className="mt-4 grid gap-2">
        {answers?.length ? (
          answers.map((a) => (
            <button
              key={a.id}
              type="button"
              onClick={() => setOpen(a.id)}
              className="rounded-xl border border-line p-3 text-left transition hover:border-ink-faint/60"
            >
              <div className="flex items-center gap-2">
                {a.status === "review_required" ? <Badge tone="change">нужна проверка</Badge> : <Badge tone="good">актуален</Badge>}
                <span className="text-xs text-ink-faint">{a.as_of ? `на ${day(a.as_of)}` : "на сегодня"}</span>
              </div>
              <p className="mt-1.5 line-clamp-2 text-sm">{a.question}</p>
            </button>
          ))
        ) : (
          <p className="text-sm text-ink-soft">Сохранённых ответов нет. Найдите фрагменты и сохраните ответ с цитатами.</p>
        )}
      </div>
      <Dialog
        open={open !== null}
        onOpenChange={(v) => !v && setOpen(null)}
        title={detail.data?.question ?? "Ответ"}
        description={detail.data ? (detail.data.as_of ? `Вопрос на ${day(detail.data.as_of)}` : "Вопрос о текущем состоянии") : undefined}
      >
        {detail.data && (
          <div className="grid gap-4">
            {detail.data.answer_text && <p className="rounded-xl bg-paper-2 p-4 text-sm">{detail.data.answer_text}</p>}
            {detail.data.events.map((e) => (
              <div key={e.id} className={cn("flex items-start gap-2 rounded-xl px-4 py-3 text-sm", e.status === "review_required" ? "bg-change-soft/60" : "bg-paper-2")}>
                {e.status === "review_required" ? <AlertTriangle className="mt-0.5 size-4 text-change" /> : <Check className="mt-0.5 size-4 text-good" />}
                <span>
                  {e.reason}
                  {e.status === "reviewed" && <span className="text-ink-faint"> · проверено</span>}
                </span>
              </div>
            ))}
            <h4 className="text-xs font-semibold uppercase tracking-wider text-ink-faint">Цитаты</h4>
            {detail.data.citations.map((c) => (
              <div key={c.passage_id} className="rounded-xl border border-line p-3">
                <div className="mb-1 flex items-center gap-2 text-xs">
                  <span className="font-semibold">{c.title}</span>
                  <Badge>ред. {c.version_number}</Badge>
                  {c.changed_since && <Badge tone="change">изменилась в последней редакции</Badge>}
                </div>
                <p className="text-sm text-ink-soft">{c.text}</p>
              </div>
            ))}
            {detail.data.status === "review_required" && (
              <div className="flex justify-end">
                <Button onClick={() => review.mutate(detail.data!.id)} disabled={review.isPending}>
                  <Check /> Отметить как проверенный
                </Button>
              </div>
            )}
          </div>
        )}
      </Dialog>
    </Card>
  );
}

