# RUNBOOK - Kontur-0.3B

Статус: фаза 2/7. Числа производительности - `оценка`, заменяются замером.

## Что это

Младшая модель линейки: `Kontur-Core` 299.2M, `kontur-tok` 32k, Телеграф, Colab-only pretrain + SFT. Тот же код и схема конфига, что у 3B; отличается ширина и бюджет.

## Артефакты

| Артефакт | Путь |
| --- | --- |
| Конфиг pretrain | `kontur-core/configs/kontur-0.3b.yaml` |
| Конфиг SFT | `kontur-core/configs/kontur-0.3b-sft.yaml` (фаза 5) |
| Ноутбук | `kontur-core/kontur_colab.ipynb` |
| Данные на Drive | `/content/drive/MyDrive/kontur/{shards,holdout,kontur-tok.json}` |
| Чекпоинты на Drive | `/content/drive/MyDrive/kontur/ckpt` |
| Отчёты | `/content/drive/MyDrive/kontur/{eval.json,agent_eval.json}` |

## Кнопки

| Кнопка | Команда | Выход |
| --- | --- | --- |
| 0. Stack check | ноутбук, ячейка 0 | версии torch/triton/tokenizers/datasets/fla, GPU, VRAM |
| A. Data | `python colab_setup.py --config data_streaming.yaml --out-drive ... --tokens 1e10` | шарды, holdout, `kontur-tok.json`, `manifest.json`, `state.json` |
| B. Pretrain | `python src/train_phase2.py --config configs/kontur-0.3b.yaml` | `ckpt_*.pt`, лог loss/tok-s/VRAM |
| C. SFT | `python src/train_sft.py --config configs/kontur-0.3b-sft.yaml` | SFT-чекпоинт |
| D. Eval | `python src/eval.py ...` + `src/eval_code.py` + `src/eval_agent.py` | JSON-отчёты |
| E. Demo | `python src/agent.py --ckpt ... --task eval_tasks/...` | транскрипт Телеграф |

## Данные (фаза 3)

- Перед сборкой принять условия `bigcode/starcoderdata` на HF (gated=auto) и положить `HF_TOKEN` в Colab Secrets. Без токена сборка падает на `required`-источнике - это защита от молчаливого Python-only микса.
- 10B токенов = 200 шардов по 50M (~20 ГБ) + holdout 2% (~0.4 ГБ); пишется сразу на Drive, `state.json` каждые 20000 документов.
- Сборка резюмируемая, но `sources` между сессиями не переупорядочивать: resume-ключи содержат индекс источника.
- Токенизатор: 200k документов из того же микса (включая диффы), 64 спецтокена, `tok_version` пишется в manifest шардов и сверяется при загрузке чекпоинта.
- Проверка: `python src/data_report.py --shards .../shards --holdout .../holdout --tokenizer .../kontur-tok.json --config data_streaming.yaml --min-tokens 10000000000` - версии, доли категорий, чтение начала шардов, контаминация holdout→train по 32-токенным окнам (сэмпл).

## Бюджет (оценка, проверить биллинг)

| Прогон 0.3B | A100-80 30% MFU | L4 | CCU (оценка) |
| --- | --- | --- | --- |
| 100M токенов | 0.6 ч | 3.3 ч | ~10 |
| 0.5B токенов | 2.8 ч | 17 ч | ~42 |
| 2B токенов | 11.2 ч | 67 ч | ~168 |
| 5B токенов | 28 ч | 167 ч | ~420 |
| 10B токенов | 56 ч | 334 ч | ~840 |

Бюджет зафиксирован: pretrain 2B токенов (`tokens_total: 2000000000`), шарды на 10B. 2B ≈ 168 CCU (оценка) влезает в 200 CCU/мес с запасом на SFT/eval; 5B оставлен как stretch на будущее.

## Сессия Colab

1. Runtime: A100-80 (база), L4 - fallback.
2. `HF_TOKEN` из Colab Secrets, Drive mount.
3. A: сборка данных резюмируемая (`state.json`), повторный запуск продолжает.
4. B: `ckpt_every_minutes: 20`, `keep: 2`, `auto_resume: true`; чекпоинт 0.3B ≈ 3.6 ГБ (fp32 weights + AdamW). В `event: checkpoint` смотреть `S_norm_4k`: рост на порядки - сигнал нестабильности GDN-2.
5. Перед концом сессии - штатный выход по `--max-hours` (фаза 4), не дожидаться обрыва.
6. После обрыва: перезапустить ячейку B, проверить `event: start` с `resume_step > 0`.
7. C, D, E - отдельными сессиями после B.

## Проверки перед запуском

- [x] Фаза 1: bench, решения, runbook.
- [x] Фаза 2: proxy-gate (STE, `‖S_t‖`, μP) на реальных данных.
- [ ] Фаза 3: 10B шардов, токенизатор, holdout.
- [ ] Фаза 4: 3 рестарта без потери позиции, `--max-hours`.
- [ ] Фаза 5: SFT dry-run, маска лосса.
- [ ] Фаза 6: agent/eval harness на нетренированной модели.
- [ ] Фаза 7: мини-прогон end-to-end.

## Аварийные ситуации

| Симптом | Действие |
| --- | --- |
| `tok_version mismatch` | не продолжать; пересобрать токенизатор/шарды согласованно |
| `required source ... failed` | принять условия gated-датасета и проверить `HF_TOKEN`; сборка не начнётся, пока источник не открылся |
| OOM на A100-40 | micro_batch 1, activation checkpointing on, проверить bench |
| Чекпоинт на Drive дольше 60 с | писать локально, копировать в фоне; интервал 40 мин |
| A100 недоступен | L4, вдвое-втрое дольше; бюджет пересчитать |
| Loss растёт после resume | сверить `step/tokens/shard_offset`, проверить `tok_version` |
| Телеграф невалиден | валидатор + повтор; FSM только после MVP |

## Приёмка MVP

- holdout CE/perplexity в отчёте;
- FIM/дописывание - baseline;
- Телеграф валиден ≥ 95%;
- патч применяется ≥ 70%;
- агентный цикл без падений на 30 задачах, success rate в отчёте.
