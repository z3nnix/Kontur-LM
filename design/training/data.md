# Данные

Плотный, отфильтрованный от мусора код + синтетика + агентные траектории; mmap-uint16-шарды; **~70B качественных токенов** на фазу-2. Не сырой скрейп интернета. `задано` + `цель`

## Смесь

Основная фаза-2 (структура `задано`, точные пропорции `требует эксперимента`):

**Смесь `code 0.70 / tech_docs_reasoning 0.20 / russian 0.10`** (`assemble_mix`, доли нормализуются/клампятся/перемешиваются). Отфильтрованные + дедуп. `задано`

```text
70% code:
   C, C++, Go, Rust, Python, shell, Makefile, CMake, x86_64/RISC-V asm, …
   the-stack-v2-dedup / starcoderdata (строго языки; отсев minified/generated + lockfiles; license) + commitpackft (правка->дифф)
20% tech_docs_reasoning:
   техдоки (RFC, man, fineweb-edu CS, peS2o) + рассуждения/Q&A (StackExchange, GitHub Issues/PR, commitpackft)
   + неформальная постановка -> техрешение; синтетические разборы; синтетические патчи (distillation.md); траектории Телеграф (позже SFT)
10% russian:
   fineweb-2 rus_Cyrl; технический + живой разговорный/диалоговый; блоги/форумы/баг-репорты
```

**Источники подтверждаются в Colab** (имена/split/config/поля/license HF `datasets`, `streaming=True`); см. `kontur-core/data_streaming.yaml`. `VERIFY_IN_COLAB`.

**Два режима пайплайна:** `local` (рекурсивно локальные директории; smoke + сборка словаря; исключение бинарников/`.git`/сборочных артефактов/lockfiles; gzip+man) и `streaming` (HF `datasets streaming=True`, без скачивания всего; `interleave` 70/20/10; одна команда; выгрузка шардов + manifest + kontur-tok + checkpoints на Google Drive). Выход одинаковый: filtering→`kontur-tok`→uint16-`.bin`→manifest→`read_batch`, holdout отдельно, `tok_version`. `kontur-core/src/corpus.py`, `kontur-core/src/kontur_tok.py`, `kontur-core/src/corpus_streaming.py`.

Фаза-1 smoke 0.3B: 5B токенов чистого bf16-прогона (сходимость GDN-2 + μP), затем STE. `задано`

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
- Тернарный 3.5B на ~70B + distillation - `не проверено`; BitNet-референсы используют существенно больше токенов.
