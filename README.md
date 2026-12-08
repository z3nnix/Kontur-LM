# Kontur Language Model
Экспериментальная кодинг-модель.

## Компоненты
* `KonturCore`: Gated DeltaNet-2, SwiGLU, RMSNorm, `BitLinear`, μP.
* `kontur-tok`: byte-level BPE, vocab `32768`, `64` спецтокена.
* Pretrain (`kontur-core/src/train_phase2.py`): `kontur-core/configs/kontur-0.3b.yaml`, CE, `tokens_total=2B`.
* Данные (`kontur-core/data_streaming.yaml`): `code=0.85`, `tech_docs_reasoning=0.10`, `russian=0.05`, uint16-шарды, holdout, проверка контаминации.
* SFT (`kontur-core/src/build_sft.py`, `train_sft.py`): `kontur-core/configs/kontur-0.3b-sft.yaml`, Telegraf, loss только по ассистенту, `tokens_total=1M`. Данные процедурные/из репо; `verified_build=false`, `verified_tests=false`, если не проверено отдельно.
* Чекпоинты (`ckpt_*.pt`): `checkpoint_version`, `tok_version`, `step`, `tokens`, `shard_index`, `shard_offset`, optimizer/RNG, `keep`, `auto_resume`, `resume_from`. Запись через `.tmp` + `os.replace` + `fsync`. При битом файле — откат только на совместимый более старый чекпоинт.
* Сессия: `max_hours`, `stop_at`, `stop_margin_minutes`, `ckpt_every_minutes`, `ckpt_every_steps`, `stop_reason`.
* Evals и агент: `eval.py` (holdout CE/perplexity + sample), `eval_agent.py`, `eval_code.py`, `eval_tasks/`, `agent.py` (`agent` и `scripted`, песочница).
* Mini-run: `mini_run.py`, `kontur_mini_artifacts.zip`, `--dry-run`, `reuse-data`, `reuse-pretrain`, `reuse-sft`. На реальном GPU не проверялся.
* Запуск: `kontur_run.sh`, `kontur-core/kontur_launch.py`, опционально `kontur-core/kontur_any_service.ipynb` (остальные ноутбуки — старые/простые обёртки).

## Запуск
Нужны CUDA, PyTorch, `triton`, `FLA` и постоянный `WORK_DIR`. `kontur_launch.py` ставит pinned-пакеты (кроме `--skip-pip`); `--install-torch` дополнительно ставит `torch` и `triton`. Версии зафиксированы в `kontur-core/kontur_launch.py`.

```bash
git clone https://github.com/z3nnix/Kontur-LM.git /content/kontur

python /content/kontur/kontur-core/kontur_launch.py \
  --repo-dir /content/kontur \
  --work-dir /content/drive/MyDrive/kontur \
  --session-hours 11 \
  --stop-margin-minutes 20

```

```bash
HF_TOKEN=... ./kontur_run.sh

```

Для gated-источников (включая `bigcode/starcoderdata`) нужен `HF_TOKEN` и принятые условия на HF. Секреты в репо, ноутбуки и логи не класть. Локальный `kontur-core/.env` в git-игноре (`kontur-core/.env.example` — шаблон).

`kontur_launch.py` собирает токенизатор, шарды, holdout и итоговый конфиг (`state.json`). Токенизатор, шарды и `ckpt_*.pt` в git не трекаются. Порядок `sources` не менять, шарды append-only, `total_tokens` может расти.

Из `kontur-core/`:

```bash
python src/train_phase2.py --config configs/kontur-0.3b.yaml

python src/build_sft.py --out /path/to/sft \
  --n-seeds 100 --n-procedural 1000 --holdout-frac 0.02

python src/train_sft.py --config configs/kontur-0.3b-sft.yaml

```

В SFT задаются `kontur_tok`, `sft_data`, `sft_holdout`, `out`, `resume_from` (pretrain-чекпоинт). Если в `out` уже есть чекпоинт, `auto_resume` продолжает его; `resume_from` — warm start. `kontur_tok`, `tok_version` шардов, `n_vocab` и shape чекпоинта должны совпадать.

## Evals и агент

Из `kontur-core/`. В `--ckpt` указывать реальный `ckpt_*.pt` (`latest.pt` штатно не пишется, если не создан внешне).

```bash
python src/eval.py \
  --kontur-tok /path/to/kontur-tok.json \
  --shards /path/to/shards \
  --holdout /path/to/holdout \
  --ckpt /path/to/checkpoint.pt \
  --max-batches 32 --gen-tokens 64 \
  --out-json /path/to/eval.json

python src/eval_agent.py \
  --kontur-tok /path/to/kontur-tok.json \
  --ckpt /path/to/checkpoint.pt \
  --tasks eval_tasks \
  --max-tasks 30 --max-turns 12 \
  --out-json /path/to/agent_eval.json

python src/eval_code.py \
  --kontur-tok /path/to/kontur-tok.json \
  --ckpt /path/to/checkpoint.pt \
  --max-tasks 30 \
  --out-json /path/to/code_eval.json

python src/agent.py \
  --kontur-tok /path/to/kontur-tok.json \
  --ckpt /path/to/checkpoint.pt \
  --repo /tmp/opencode/demo-repo \
  --task "Inspect hello.c. Keep it unchanged if it already works." \
  --max-turns 8 \
  --transcript /path/to/demo_transcript.json

```

Песочница: безопасные относительные пути, allowlist команд, лимиты времени/вывода, очищенное окружение, `peek` до `patch`, патч через `@@`, валидатор + ретрай. Изоляция сети зависит от `bwrap` / `unshare` (иначе урезанный фолбэк, нужен внешний контейнер). Недоверенный сгенерированный код без песочницы не запускать.

Mini-run:

```bash
python kontur-core/src/mini_run.py \
  --repo-dir . \
  --work-dir /tmp/opencode/kontur-mini \
  --pretrain-tokens 20M --sft-tokens 5M \
  --session-hours 11 --stop-margin-minutes 20

```

Цикл `20–50M` pretrain, `5–10M` SFT, `A→B→C→D→E` на новом `WORK_DIR`.
