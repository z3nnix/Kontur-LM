# RUNBOOK - Kontur-0.3B

Статус: фаза 2/7. Числа производительности - `оценка`, заменяются замером.

## Что это

Младшая модель линейки: `Kontur-Core` 299.2M, `kontur-tok` 32k, Телеграф, Colab-only pretrain + SFT. Тот же код и схема конфига, что у 3B; отличается ширина и бюджет.

## Артефакты

| Артефакт | Путь |
| --- | --- |
| Конфиг pretrain | `kontur-core/configs/kontur-0.3b.yaml` |
| Конфиг SFT | `kontur-core/configs/kontur-0.3b-sft.yaml` (фаза 5) |
| Ноутбук | `kontur-core/kontur_any_service.ipynb`; `kontur-core/kontur_colab_one_click.ipynb`; `kontur-core/kontur_colab.ipynb` |
| Данные на Drive | `/content/drive/MyDrive/kontur/{shards,holdout,kontur-tok.json}` |
| Чекпоинты на Drive | `/content/drive/MyDrive/kontur/ckpt` |
| Отчёты | `/content/drive/MyDrive/kontur/{eval.json,agent_eval.json}` |

## Кнопки

| Кнопка | Команда | Выход |
| --- | --- | --- |
| 0. Stack check | ноутбук, ячейка 0 | версии torch/triton/tokenizers/datasets/fla, GPU, VRAM |
| A. Data | `python colab_setup.py --config data_streaming.yaml --out-drive ... --tokens 1e10` | шарды, holdout, `kontur-tok.json`, `manifest.json`, `state.json` |
| B. Pretrain | `python src/train_phase2.py --config configs/kontur-0.3b.yaml` | `ckpt_*.pt`, лог loss/tok-s/VRAM |
| C. SFT | `python src/build_sft.py --out ...` + `python src/train_sft.py --config configs/kontur-0.3b-sft.yaml` | SFT-чекпоинт |
| D. Eval | `python src/eval.py ...` + `src/eval_code.py` + `src/eval_agent.py` | JSON-отчёты |
| E. Demo | `python src/agent.py --kontur-tok ... --ckpt ... --repo ... --task ...` | транскрипт Телеграф |

## 4.5 Portable notebook

**Один ноутбук:** `kontur-core/kontur_any_service.ipynb`. Colab + Kaggle + local GPU. `REPO_URL`, `REPO_DIR`, `WORK_DIR`, `SESSION_HOURS`, `STOP_MARGIN_MINUTES`, `HF_TOKEN`, `TOKENS_TOTAL`, `DATA_TOKENS`, `SFT_TOKENS_TOTAL`.
- **Colab:** `/content/kontur`; `/content/drive/MyDrive/kontur`; `google.colab.drive`; Colab Secrets `HF_TOKEN`.
- **Kaggle:** `/kaggle/working/Kontur-LM`; `/kaggle/working/kontur`; Kaggle Secrets `HF_TOKEN`; internet + GPU; persistence via outputs or attached Kaggle datasets; disk quota. No `google.colab`.
- **local:** persistent `WORK_DIR`, CUDA, `.env`, `KONTUR_HOME`, `OUT_DRIVE`.
- CLI `kontur-core/kontur_launch.py`; `kontur_run.sh`; shell wrappers.
- Buttons **A-E** + **0 stack check** + **4.5 portable** + **Phase 7 mini-run**; re-run resumes `WORK_DIR/ckpt`, `WORK_DIR/sft_ckpt`, `state`, shards; auto-stop `max_hours`, `stop_at`, `stop_margin_minutes`, `ckpt_every_minutes`, `keep`.
- Push `kontur_launch` + `kontur_any_service` to remote before cloning from empty runtime; repo itself need not be local.

## Данные (фаза 3)

- Перед сборкой принять условия `bigcode/starcoderdata` на HF (gated=auto) и положить `HF_TOKEN` в Colab Secrets. Без токена сборка падает на `required`-источнике - это защита от молчаливого Python-only микса.
- 10B токенов = 200 шардов по 50M (~20 ГБ) + holdout 2% (~0.4 ГБ); пишется сразу на Drive, `state.json` каждые 20000 документов.
- Сборка резюмируемая, но `sources` между сессиями не переупорядочивать: resume-ключи содержат индекс источника.
- Токенизатор: 200k документов из того же микса (включая диффы), 64 спецтокена, `tok_version` пишется в manifest шардов и сверяется при загрузке чекпоинта.
- Проверка: `python src/data_report.py --shards .../shards --holdout .../holdout --tokenizer .../kontur-tok.json --config data_streaming.yaml --min-tokens 10000000000` - версии, доли категорий, чтение начала шардов, контаминация holdout→train по 128-токенным окнам (сэмпл).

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

## Фаза 5 - Телеграф + SFT

```bash
python src/build_sft.py --out /content/drive/MyDrive/kontur/sft \
  --n-seeds 100 --n-procedural 1000 --holdout-frac 0.02
python src/train_sft.py --config configs/kontur-0.3b-sft.yaml
```

- **Телеграф:** `<|think|>`, `<|grep|>`, `<|peek|>`, `<|patch|>`, `<|build|>`, `<|tool_result|>`, `<|ok|>`, `<|error|>`; validator; escaping; no raw reserved inside payload; no nesting; patch `@@`, `-`, `+`; `<|peek|>` before `<|patch|>`.
- **Rendering:** `render_system`, `render_user`, `render_tool_result`, `render_assistant`.
- **Masking:** assistant-only; system/user/tool_result/prompt masked; shifted targets; `masked_tokens`, `masked_per_sec`, `eval_loss`.
- **Data:** `data/sft_seeds.json` 100 repo-authored seeds + procedural `grep→peek→patch→build`; optional `--input-jsonl` public reformat; `verified_build`, `verified_tests`, `--require-verified`; dedup; `sft_train`, `sft_holdout`; rejected sample; honest `source`, `verified_build=false` unless independently verified.
- **SFT:** `kontur-0.3b-sft.yaml`; `resume_from` pretrain; `tok_version`; muP; bitlinear; STE shadow; `allow_neg_eigval`; `seq_len=4096`; packing; `tokens_total=1_000_000`; lower LR `3e-4`; `warmup`, `end_lr`, `epochs`, `micro_batch`, `accum`; `max_hours`, `stop_at`, `stop_margin_minutes`; `ckpt`, `keep`, `auto_resume`; `eval_batches`.
- **Smoke:** `python src/train_sft.py --dry-run`; `python -m unittest kontur-core.tests.test_telegraf_sft`; **SFT-лосс падает на 1M** - real GPU + verified data + pretrain checkpoint, not measured in CPU repo dry-run.

## Фаза 6 - агент + evals

```bash
python src/eval_agent.py --kontur-tok ... --ckpt ... --tasks kontur-core/eval_tasks --max-tasks 30 --out-json agent_eval.json
python src/eval_code.py --kontur-tok ... --ckpt ... --max-tasks 30 --out-json code_eval.json
python src/agent.py --kontur-tok ... --ckpt ... --repo /tmp/demo --task "..." --transcript demo_transcript.json
```

- **Agent:** `grep` rg/Python; `peek`; `patch` anchor + unified diff; `build`; safe relative paths; no absolute escape; `peek` before `patch`; short patches; tool results; `retry`; `max_turns`; grammar validation; transcript.
- **Sandbox:** temp repo; no network attempts `bwrap --unshare-net` / `unshare -n`, otherwise scrubbed env + allowlist + timeout + no-network policy **requires container**; no secrets; allowed commands; `make`, `cmake`, `ctest`, `ninja`, `meson`, `gcc`, `cc`, `g++`, `clang`, `go`, `cargo`, `rustc`, `pytest`, `python -m unittest`, `python -m pytest`, safe `mypy`, `ruff`; no shell `; && || | > <`, no `sudo`, `curl`, `wget`, `git`, `sh`, `bash`, arbitrary `python -c`; CPU/RAM/FSIZE rlimits; process-group kill; output/time caps; hidden test injection only for verification.
- **Eval agent:** `format_validity`, `patch_apply`, `build_ok`, `tests_pass`, `pass@1`, `turns`, `retries`, `n_tasks`; 30 tasks `eval_tasks` + per-task `hidden` + `setup`; disjoint from SFT.
- **Eval code:** FIM `<|fim_prefix|>`, `<|fim_middle|>`, `<|fim_suffix|>`; exact match; compile rate; pass@1; 30; `eval_code`.
- **Unconditioned:** `eval_agent --scripted`, `eval_code --scripted`, unit tests; trained checkpoint `CUDA` run separate.

## Фаза 7 - end-to-end mini + notebook + runbook

```bash
python kontur-core/src/mini_run.py \
  --repo-dir . --work-dir /content/drive/MyDrive/kontur/mini \
  --pretrain-tokens 20M --sft-tokens 5M \
  --session-hours 11 --stop-margin-minutes 20
python kontur-core/src/mini_run.py --dry-run --pretrain-tokens 20M --sft-tokens 5M
```

- **Mini:** pretrain **20–50M** + SFT **5–10M** + eval + demo in temp repo. `A→B→C→D→E`. Fresh `WORK_DIR`; `reuse-data`, `reuse-pretrain`, `reuse-sft`.
- `mini_run` calls `kontur_launch`, `build_sft`, `train_sft`, `eval.py`, `eval_agent`, `eval_code`, `agent`; `kontur-0.3b-sft.mini.yaml`.
- **Notebook `kontur_any_service`:** setup + A-E + Phase7; Colab + Kaggle + local; `HF_TOKEN`; session retries; auto-resume; `max_hours`; `stop_at`; `stop_margin`; `ckpt`; `keep`; checkpoint corrupt; `tok_version`; `S_norm_4k`; `data_report`.
- **Token/time budget:** `mini_run.estimate_hours(tokens,tok_s)`; measured local `1740 tok/s`, `1157 tok/s`; `pretrain 2B ≈ 11.2h A100 @30% MFU`; `2B ≈ 168 CCU`; `5B`, `10B`, `100M`, `0.5B`, `5B`, `L4`, `A100`; `2B→10B` shard reuse; `kontur-tok` reuse; session chunks; no background; `~12h`.
- **Recovery:** truncated checkpoint fallback; `checkpoint_corrupt`; `ckpt_*.pt`; `latest.pt`; `tmp`; `os.replace`; `fsync`; `state.json`; `checkpoint_version`; `shard_index`, `shard_offset`; `tokens`; `step`; `resume_step`; `resume_shard`; `tok_version mismatch`; `n_vocab`; `no tokens`; `HF_TOKEN`; gated `starcoderdata`; `required source`; `source_error`, `source_stop`, `source_exhausted`, `category_exhausted`; `shortfall`; `partial`.
- **Disconnect:** re-run; `auto_resume`; Kaggle outputs/dataset or Colab Drive; session `max-hours`; `stop-at`; `stop-margin`; retry 3; output cap.
- **CCU:** check `checkpoint_mb_per_s`, `checkpoint_seconds`, `checkpoint_bytes`, `wall_seconds`, `tokens_per_sec`, `S_norm_4k`, `masked_tokens`, `SFT`, `eval`; choose `ckpt_every_minutes`; `keep`; Drive capacity.
- **Export ZIP:** `kontur_mini_artifacts.zip`; `kontur-tok.json`, `pretrain_checkpoint.pt`, `sft_checkpoint.pt`, `eval.json`, `agent_eval.json`, `code_eval.json`, `demo_transcript.json`, `shards_manifest`, `holdout_manifest`, `data_report`, resolved configs; `RUNBOOK`.
- **Gate:** mini model emits valid Telegraf; patch applies; build/test or demo passes; eval JSON; ZIP; then change config + buttons. `7/7` only after real GPU mini-run verified.

## Приёмка MVP

- holdout CE/perplexity в отчёте;
- FIM/дописывание - baseline;
- Телеграф валиден ≥ 95%;
- патч применяется ≥ 70%;
- агентный цикл без падений на 30 задачах, success rate в отчёте.
