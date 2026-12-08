# Kontur - design notes

Kontur - local coding model на рекуррентно-ассоциативном ядре. `design/` содержит архитектуру, обучение, inference, agent/eval research. Текущая запускаемая документация - [README](../README.md), [RUNBOOK](../RUNBOOK.md), checked-in code/configs/tests.

Target модель **Kontur-3B**: `3,575,127,808` params total; ~3.322B ternary + ~0.253B bf16; см. [architecture/sizing.md](architecture/sizing.md). Архитектура - **Kontur-Core**. Current checked-in model `Kontur-0.3B`; pretrain/SFT pipeline exists; trained checkpoint нет. `kontur-tok` implemented. `konturd`, `kontur-cli`, `.kstate`, FSM constrained decoding - planned, not checked-in. Checked-in `kontur-core/src/agent.py`, `telegraf`, evals, sandbox. `kontur-cli` в docs - target name, actual agent - `kontur-core/src/agent.py`. Protocol **Телеграф**.

## Статус

`draft`. Current / prototype / planned / measured / target explicitly separated. Checked-in tests/dry-runs prove code paths, not trained model quality. Numbers/formulas marked below; don't treat `задано` as measured. Source of truth for current runs - README/RUNBOOK + configs.

### Легенда статусов

| Метка | Значение |
| --- | --- |
| `задано` | решение принято, значение фиксировано |
| `цель` | целевое значение, не измерено на практике; цель→замер |
| `оценка` | расчётное значение, нужна проверка |
| `проверено` | сверено с первоисточником/референсом/кодом |
| `не проверено` | гипотеза, не подтверждена экспериментом |
| `требует эксперимента` | нужна абляция/замер, цифра не утверждается |

Числа производительности (tok/s, VRAM, мс, качество, сравнения с внешними моделями) **не утверждаются как факт**, пока не помечены `проверено` с источником замера. Цели помечаются `цель`.

## Источник истины

- Математика Gated DeltaNet-2 - официальный референс `NVlabs/GatedDeltaNet-2` (`lit_gpt/gdn2.py`, Triton-ядра `gdn2_ops`), статья arXiv:2605.22791; база Gated DeltaNet - arXiv:2412.06464 (ICLR 2025). Формулы в [architecture/gdn2.md](architecture/gdn2.md) сверены с кодом референса.
- Тернарность - BitNet b1.58 (arXiv:2402.17764), рецепт BitNet 2B4T; см. [architecture/bitlinear.md](architecture/bitlinear.md).
- Обучение - [training/](training/); RLVR/GRPO, distillation, μP; см. соответствующие файлы.
- Инференс - [inference/](inference/); точные поля `.kstate` и сокет-протокол фиксируются в [inference/state.md](inference/state.md), [inference/konturd.md](inference/konturd.md).
- Протокол агента - [agent/telegraf.md](agent/telegraf.md); grammar + FSM + тест-векторы.
- Решения - [decisions.md](decisions.md).

Стиль документов - по скиллу `docs` (не-aislop): доказательства до прозы, первое предложение - факт, `#`/`##`, `###` не чаще двух раз, таблицы для контрактов, явные ограничения и статус, без emoji/бейджей, пустые разделы удаляются, примеры воспроизводимы.

## Naming

| Сущность | Имя |
| --- | --- |
| Проект | `Kontur` |
| Модель | `Kontur-3B` |
| Архитектура | `Kontur-Core` |
| Инференс-демон | `konturd` |
| CLI/агент | `kontur-cli` |
| Токенизатор | `kontur-tok` |
| Протокол | `Телеграф` |
| UNIX-сокет | `/run/kontur.sock` |
| Снапшот состояния | `.kstate` |
| Бинарные шарды данных | `.bin` (uint16, mmap) |

## Порядок чтения

1. [goals.md](goals.md) - цели, не-цели, критерии успеха, целевое железо.
2. [architecture/model.md](architecture/model.md) - Kontur-Core.
3. [architecture/gdn2.md](architecture/gdn2.md) - полная математика памяти.
4. [architecture/bitlinear.md](architecture/bitlinear.md) - тернарные слои.
5. [architecture/sizing.md](architecture/sizing.md) - параметры, состояние, VRAM.
6. [training/](training/) - tokenizer → data → distillation → optimization → phases → SFT → RLVR.
7. [evaluation.md](evaluation.md) - бенчмарки, абляции, hardware-замеры, критерии фальсификации.
8. [inference/](inference/) - konturd, kernels, packing, state, hardware.
9. [agent/](agent/) - Телеграф, kontur-cli, fork-and-verify.
10. [decisions.md](decisions.md) - что решено, что `Done/Started/Next`.

## Структура

```text
design/
├── README.md
├── goals.md
├── decisions.md
├── glossary.md
├── architecture/
│   ├── model.md
│   ├── gdn2.md
│   ├── bitlinear.md
│   └── sizing.md
├── training/
│   ├── tokenizer.md
│   ├── data.md
│   ├── distillation.md
│   ├── optimization.md
│   ├── phases.md
│   ├── sft.md
│   └── rlvr.md
├── evaluation.md
├── inference/
│   ├── konturd.md
│   ├── kernels.md
│   ├── packing.md
│   ├── state.md
│   └── hardware.md
└── agent/
    ├── telegraf.md
    └── kontur-cli.md
```

## Ограничения

- Тернарная `b1.58` + Gated DeltaNet-2 + 3.575B на небольшом token budget - **не подтверждённая комбинация**; гейтится фазой-1 smoke и абляциями ([evaluation.md](evaluation.md)).
