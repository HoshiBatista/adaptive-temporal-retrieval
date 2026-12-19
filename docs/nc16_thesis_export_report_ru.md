# Пункт5 — проверяемый черновик диплома и презентации

Собраны четыре локальных артефакта в `artifacts/thesis_nc16_v2`:

- `thesis.docx` — текст из13явно перечисленных Markdown inputs с оглавлением;
- `thesis.html` — тот же текст с встроенными картинками/MathML;
- `defense.pptx` —17слайдов, включая титульный;
- `defense.html` — автономная HTML-презентация с встроенными ресурсами.

Веса, raw datasets, чужие исходные тексты и личные документы в комплект не добавлены.
Exports остаются ignored; исходники и небольшой build manifest находятся в Git.
Относительные ссылки на дополнительные отчёты требуют исходного дерева репозитория;
они не являются встроенным автономным архивом всех свидетельств.

## Что проверено

Pandoc3.9 через isolated `pypandoc_binary==1.17`, полученный из
[PyPI](https://pypi.org/project/pypandoc-binary/1.17/); research/service dependencies
не менялись. Binary hash записан в manifest. В build нет скрытой установки Pandoc
или загрузки картинок из сети: изображения предварительно проверяются как локальные.
Все4Pandoc stderr logs пусты, process exit0. HTML не содержит удалённых script/image/
stylesheet assets или внешних CSS imports; обычные библиографические web links остаются.

DOCX XML/ZIP проверен:2054paragraphs,45tables,9media files; это структурные числа,
не число страниц и не подтверждение идеальной вёрстки. PPTX XML содержит17slides.
В исходниках17нумерованных speech sections соответствуют17слайдам. Отдельная
thesis xref проверка:62sections,44captioned tables,9figures,0problems; DOCX tables
включают также таблицы вне набора нумерованных глав этой проверки.

В главу результатов включён NC16 с таблицей6.33 и figure6.9; отрицательные и
неубедительные выводы сохранены. Speech сохраняет существующие numerical guards;
все79зарегистрированных положений проходят. Новые slides не заявляют общего выигрыша
router или независимого temporal skill. В approximate speech count938слов; при
110–130слов/мин это7,22–8,53мин до учёта пауз/показа. **Репетиция вслух не измерялась**,
тайминг8,5мин остаётся планом.

Сценарий demo перепроверен по actual API/UI: разные deployments не смешиваются,
не предлагается удалить старую KB, нет обещаний старта за секунды/миграции Postgres
одной строкой. Отсутствующий web toggle include_unknown не выдуман: параметр можно
показать через API `/docs`. Обновление citation даёт review_required, не gold false.
Сам сценарий не засчитан новым live browser/end-to-end rehearsal.

## Оставшиеся ограничения

- Шаблон и титульный лист вуза не предоставлены; ГОСТ-соответствие не подтверждено.
- Финальная пагинация, открытие в Word/PowerPoint и визуальная проверка всех страниц
  не выполнены. Оглавление при необходимости обновить в офисном редакторе.
- PDF не построен: PDF/LaTeX engine в эту работу не устанавливался.
- Первая draft-сборка v1 сохранена; итоговая v2 включает исправленные подписи новой
  таблицы/рисунка после xref check. Никакие научные результаты при этом не менялись.
- Стабильность byte-for-byte Office binaries между другими версиями/хостами не заявлена;
  manifest фиксирует именно эти outputs и исходники, команда воспроизводит процедуру.

## Команды

```
.venv/bin/python experiments/build_nc16_thesis.py \
  --pandoc /path/to/local/pandoc --output artifacts/thesis_new_export
.venv/bin/python experiments/build_nc16_thesis.py \
  --verify --output artifacts/thesis_nc16_v2
.venv/bin/pytest -q tests/test_nc16_thesis_build.py tests/test_thesis_numbers.py tests/test_thesis_xrefs.py
```

Повторная сборка требует нового output directory, старые версии не перезаписываются.
`--verify` не запускает Pandoc/сеть: сверяет builder/source/output hashes и повторяет
Office structural checks. [Build manifest](../experiments/results/nc16_thesis_build_v1.json).
