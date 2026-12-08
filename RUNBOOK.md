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

## Portable launcher (Colab / любой GPU-сервис)

Одношаговый запуск с пустого runtime; **ничего локального не нужно**, кроме `HF_TOKEN`.

```bash
git clone https://github.com/z3nnix/Kontur-LM.git /content/kontur
python /content/kontur/kontur-core/kontur_launch.py \
  --repo-dir /content/kontur \
  --work-dir /content/drive/MyDrive/kontur \
  --session-hours 11 \
  --stop-margin-minutes 20
```

Любая persistent dir подойдёт; на Colab `work-dir` можно не задавать - будет `/content/drive/MyDrive/kontur`.

Что делает `kontur_launch.py`:
1. `pip install` pinned (`tokenizers==0.23.3`, `datasets==5.2.0`, `einops`, `pyyaml`, `flash-linear-attention==0.6.1`); `--skip-pip`; `--install-torch`.
2. `HF_TOKEN` из env / Colab Secrets / `kontur-core/.env` (**в git не коммитится, в логи не печатается**).
3. Colab Drive mount; `OUT_DRIVE` / `KONTUR_HOME`; `HF_HOME`; `PYTORCH_ALLOC_CONF`.
4. `HF_HUB_DOWNLOAD_TIMEOUT`, `HF_HUB_ETAG_TIMEOUT`.
5. Data button A → `_colab_setup`: `kontur-tok.json`, shards, holdout, `manifest`, `state`, `data_report`, `required` source checks; `--data-tokens 1e10`; `--sample-docs`; `--no-rebuild-tokenizer`; `--force-tokenizer`; `--no-data`.
6. Pretrain button B → resolved `kontur-0.3b` config on persistent dir; `tokens_total` (по умолчанию 2B); `tokens_total` override `--tokens-total`; `shards`, `kontur_tok`, `out`, `allow_neg_eigval`, `auto_resume`, `max_hours`, `stop_margin_minutes`, `ckpt_every_minutes`, `keep`.
7. `--session-hours` per session (default 11); `train_phase2 --max-hours`; **checkpoint + clean stop ~`stop-margin-minutes` (default 20) before session end**; `stop_reason=time_budget`; `checkpoint_seconds`, `checkpoint_mb_per_s`, `checkpoint_bytes`, `S_norm_4k`; corrupt checkpoint → older checkpoint; `latest.pt` / `ckpt_*.pt`.
8. `--resume-from <checkpoint>` warm-start model only; `--no-auto-resume`; re-run cell/script to continue.

**Repo-clone wrappers:** `kontur_run.sh`; `kontur-core/kontur_colab_one_click.ipynb`.

**Train hardening CLI:** `--max-hours`, `--stop-at` (`+11h`, epoch seconds, ISO time, `none`), `--stop-margin-minutes`, `--resume-from`, `--keep`, `--ckpt-every-minutes`, `--ckpt-every-steps`, `--max-hours`. Checkpoint write atomic `.tmp` + `os.replace` + `fsync` + non-empty check; `checkpoint_version`; `tok_version`; `shard_manifest`; `mup`; `S_norm_4k`.

**Session scheduling:** split `tokens_total` across N sessions by re-running; `max_hours` per session; `stop_at` explicit; checkpoint cadence shorter than session; ~12h Colab; **no background**; `S_norm_4k`; `‖S_t‖` recovery; holdout `data_report`; budget `keep`, `shard` reuse (`_colab_setup` resume; `total_tokens` grow without rewriting shards).

**Other services:** `service=local`, persistent volume `WORK_DIR`, CUDA required by `Kontur-Core`; `HF_HOME` persistent; `torch`, `triton`, `fla`; no Colab-specific paths unless `work_dir=/content/...`. `--clone` + `--clone-dir`; `REPO_URL`; `REPO_DIR`.

## Приёмка MVP

- holdout CE/perplexity в отчёте;
- FIM/дописывание - baseline;
- Телеграф валиден ≥ 95%;
- патч применяется ≥ 70%;
- агентный цикл без падений на 30 задачах, success rate в отчёте.
