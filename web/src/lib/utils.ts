import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";
import type { Method } from "./types";

export const cn = (...inputs: ClassValue[]) => twMerge(clsx(inputs));
const number = (value: number, digits: number, signed = false) =>
  new Intl.NumberFormat("ru-RU", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
    signDisplay: signed ? "exceptZero" : "auto",
  }).format(value);
export const fmt = {
  score: (value: number) => number(value, 4),
  delta: (value: number) => number(value, 4, true),
  ms: (value: number) => number(value, 1),
};
export const METHOD_INFO: Record<
  Method,
  { label: string; short: string; hint: string }
> = {
  lexical: {
    label: "BM25",
    short: "BM25",
    hint: "Лексический поиск по словам",
  },
  fast: {
    label: "Быстрый путь",
    short: "Fast",
    hint: "BM25 + дообученный E5, RRF",
  },
  var_ce: {
    label: "VAR-CE",
    short: "VAR",
    hint: "Слияние CE внутри семейств похожих редакций",
  },
  global_fused: {
    label: "Глобальное слияние",
    short: "Global",
    hint: "CE + быстрый ранг по всей сотне кандидатов",
  },
  full_ce: {
    label: "Полный CE",
    short: "CE",
    hint: "Полное переранжирование по оценке кросс-энкодера",
  },
  adaptive: {
    label: "Адаптивный поиск",
    short: "Adaptive",
    hint: "Обученная политика выбирает быстрый путь или глобальное слияние",
  },
  margin_rule: {
    label: "Правило разрыва",
    short: "Margin",
    hint: "Простое правило выбора по разрыву оценок быстрого поиска",
  },
  random_route: {
    label: "Случайный контроль",
    short: "Random",
    hint: "Воспроизводимый выбор глубокого пути с вероятностью 25%",
  },
};
export const STAGE_LABELS: Record<string, string> = {
  lexical: "BM25",
  query_encoding: "Кодирование запроса",
  dense_and_fusion: "Плотный поиск + RRF",
  version_families: "Семейства редакций",
  cross_encoder: "Кросс-энкодер",
  routing: "Выбор пути",
};
