# Данные

Плотный, отфильтрованный от мусора код + синтетика + агентные траектории; mmap-uint16-шарды; **~70B качественных токенов** на фазу-2. Не сырой скрейп интернета. `задано` + `цель`

## Смесь

Смесь `code 0.85 / tech_docs_reasoning 0.10 / russian 0.05` (`assemble_mix`, доли нормализуются/клампятся/перемешиваются). Отфильтрованные + дедуп. `задано` + `проверено` (код сборки)

```text
85% code:
   C, C++, Go, Rust, Python, shell, Makefile, CMake, TypeScript, JavaScript, Java
   starcoderdata (gated; доступ + HF_TOKEN; `required: true` - без него сборка падает, а не даёт Python-only; per-file license **не** пишется, `license_field` не задаётся; заголовок `<reponame>...<filename>...` снимается `strip_starcoder_tags`)
   + codeparrot-clean (Python, ungated) + commitpackft (правка->unified diff, `format: diff`, jsonl по языкам)
10% tech_docs_reasoning:
   fineweb-edu (CS) + peS2o (common-pile) + open-web-math + cosmopedia
5% russian:
   fineweb-2 rus_Cyrl; технический + живой разговорный (saiga_scored)
```

**Источники проверены 2026-12-07 анонимным streaming**: работают `codeparrot/codeparrot-clean`, `HuggingFaceFW/fineweb-edu`, `HuggingFaceFW/fineweb-2`, `common-pile/peS2o`, `open-web-math/open-web-math`, `HuggingFaceTB/cosmopedia`, `IlyaGusev/saiga_scored`, `bigcode/commitpackft` (только через `data_files` jsonl: repo-скрипт не грузится в `datasets` 5.x). Gated без токена: `bigcode/starcoderdata`, `bigcode/the-stack-v2-dedup`. Скриптовые и потому недоступные: `peS2o` (оригинал), `commitpackft` (как датасет), `codeparrot/github-code`, `code_search_net`. `VERIFY_IN_COLAB` для gated.

**Два режима пайплайна:** `local` (рекурсивно локальные директории; smoke + сборка словаря; исключение бинарников/`.git`/сборочных артефактов/lockfiles; gzip+man) и `streaming` (HF `datasets streaming=True`, без скачивания всего; `interleave` `85/10/5`; одна команда; выгрузка шардов + manifest + kontur-tok + checkpoints на Google Drive). Выход одинаковый: filtering→`kontur-tok`→uint16-`.bin`→manifest→`read_batch`, holdout отдельно, `tok_version`. `kontur-core/src/corpus.py`, `kontur-core/src/kontur_tok.py`, `kontur-core/src/corpus_streaming.py`.

Фаза-1 pretrain 0.3B: 2B токенов на Colab (STE), шарды строятся на 10B. `задано`

## Фильтрация качества

- дедупликация (exact + near); снятие сгенерированного мусора; license-фильтр; минимальная длина; отсев бинарного; нормализация переводов строк/кодировок (byte-level BPE не теряет, но данные чистим).
- «компилируемость/собираемость» как сигнал качества где возможно (см. RLVR-стиль фильтрацию, [sft.md](sft.md)).
- holdout: отдельный валид. набор; **проверка контаминации** бенчмарков ([evaluation.md](../evaluation.md)).

Конкретные пороги/корпус фиксируются в реализации. `требует эксперимента`

## Претокенизация и шарды

- локально на ПК → плоские **uint16 `.bin`**; `mmap`. `задано`
- детерминированный порядок шардов; **позиция в шарде** сохраняется в чекпоинте для точного resume (важно для Colab, ~12h-сессии + нет background). См. [optimization.md](optimization.md).
- FIM-трансформации детерминированным seed.

## Sequence length

- `seq_len` фиксируется в [optimization.md](optimization.md); рекурсия работает любой длины; chunked prefill инференса независим.
- Обучение на коротких последовательностях + оценка на длинных; `Stable GDN-2`-стабильность меряется отдельно.

## Sandbox и чистота RLVR

Для синтетики и RLVR: сборка/тесты в изолированном sandbox; hidden tests; anti-reward-hacking; не утекать тесты в обучающие данные. См. [rlvr.md](rlvr.md).

## Ограничения

- ~70B - цель; число токенов vs качество пересчитывается по loss/оценке после фазы-1.
- Тернарный 3.575B на ~70B + distillation - `не проверено`; BitNet-референсы используют существенно больше токенов.
