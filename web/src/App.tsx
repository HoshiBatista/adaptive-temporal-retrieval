import { useQuery } from "@tanstack/react-query";
import { Loader2, Moon, Sun, TriangleAlert } from "lucide-react";

import { SearchPage } from "@/components/SearchPage";
import { Button } from "@/components/ui/button";
import { Card, TipProvider } from "@/components/ui/primitives";
import { useTheme } from "@/hooks/useTheme";
import { api } from "@/lib/api";

export function App() {
  const { theme, toggle } = useTheme();
  const health = useQuery({
    queryKey: ["health"],
    queryFn: api.health,
    refetchInterval: (q) => (q.state.data?.status === "ready" ? 30_000 : 1_500),
  });
  const ready = health.data?.status === "ready";
  const domains = useQuery({ queryKey: ["domains"], queryFn: api.domains, enabled: ready });

  return (
    <TipProvider>
      <header className="sticky top-0 z-30 border-b border-line/70 bg-paper/80 backdrop-blur-md">
        <div className="mx-auto flex h-14 max-w-7xl items-center gap-3 px-4 sm:px-6">
          <span className="grid size-7 place-items-center rounded-lg bg-ink font-display text-sm font-semibold text-paper">
            T
          </span>
          <span className="font-display text-lg font-semibold tracking-tight">TemporalProof</span>
          <span className="ml-3 hidden items-center gap-1.5 text-xs text-ink-soft sm:inline-flex">
            <span className={ready ? "size-2 rounded-full bg-good" : "size-2 animate-pulse rounded-full bg-change"} />
            {ready ? Object.values(health.data?.models ?? {}).join(" · ") : health.data?.stage ?? "подключение"}
          </span>
          <Button variant="ghost" size="icon" className="ml-auto" onClick={toggle} aria-label="Сменить тему">
            {theme === "dark" ? <Sun /> : <Moon />}
          </Button>
        </div>
      </header>
      <main>
        {health.data?.status === "failed" ? (
          <Gate icon={<TriangleAlert className="size-6 text-change" />} title="Модели не загрузились">
            {health.data.stage}
          </Gate>
        ) : !ready || !domains.data ? (
          <Gate icon={<Loader2 className="size-6 animate-spin text-accent" />} title="Загружаем модели и индекс">
            {health.isError ? "API недоступен" : health.data?.stage ?? "подключение к API"}
            <div className="mt-2 text-xs text-ink-faint">
              Первый запуск кодирует корпус (около 2 мин), дальше векторы берутся из кэша.
            </div>
          </Gate>
        ) : (
          <SearchPage domains={domains.data} />
        )}
      </main>
    </TipProvider>
  );
}

function Gate({ icon, title, children }: { icon: React.ReactNode; title: string; children: React.ReactNode }) {
  return (
    <div className="mx-auto grid min-h-[70vh] max-w-md place-items-center px-4">
      <Card className="w-full p-8 text-center">
        <div className="mb-4 flex justify-center">{icon}</div>
        <h2 className="font-display text-2xl font-semibold">{title}</h2>
        <div className="mt-2 font-mono text-sm text-ink-soft">{children}</div>
      </Card>
    </div>
  );
}
