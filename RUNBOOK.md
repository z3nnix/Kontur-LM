# RUNBOOK - Kontur-0.3B

Pipeline checked-in; обученной Kontur-0.3B checkpoint нет. Kontur-3B - target. Real SFT/model-quality runs не измерены. Commands из `kontur-core/`, если не указано иное. Числа без checked-in measurement - estimates.

## Требования + artifacts

- CUDA; PyTorch, triton, FLA. `kontur-core/kontur_launch.py`.
- `WORK_DIR`. Secrets - env / Colab Secrets / local `.env`; `.env.example`. No secrets in repo/notebook/logs.
- `HF_TOKEN` для required/gated sources. `bigcode/starcoderdata` требует `HF_TOKEN` + accepted HF terms. No silent Python-only mix.
- `kontur-tok.json`, `shards/shard_*.bin`, `shards/manifest.json`, `shards/state.json`, `holdout`, `ckpt`, `sft`, `sft_ckpt`. `kontur-tok`, shards, checkpoints not tracked.
- `shards` `shard_tokens=50M`, `holdout_frac=0.02`. Build `10B`; Kontur-0.3B `tokens_total=2B`. Kontur-0.3B `n_vocab=32768`, `64` specials, `nparams=299,242,432`.
- `mix` `code=0.85`, `tech_docs_reasoning=0.10`, `russian=0.05`. `sources` order don't change; `sources` keys include source index.
- Pretrain `configs/kontur-0.3b.yaml`. SFT `configs/kontur-0.3b-sft.yaml`. Kontur-3B `configs/kontur-3b.yaml`, params `3,575,127,808`.
- Canonical `kontur-core/kontur_launch.py`; `kontur_run.sh`; optional `kontur_any_service.ipynb`. Other notebooks - legacy/simple.

## Проверки

Из корня:

```bash
kontur-core/.venv/bin/python -m unittest discover -s kontur-core/tests -p 'test_*.py'
```

Ожидаемо `Ran 62 tests`, `OK`. Из `kontur-core/`:

```bash
python src/train_phase2.py --dry-run
python src/train_sft.py --dry-run
python colab_setup.py --dry-run
python src/mini_run.py --dry-run --pretrain-tokens 20M --sft-tokens 5M
python src/eval_agent.py --scripted --max-tasks 30 --out-json /tmp/opencode/agent_eval.json
python src/eval_code.py --scripted --max-tasks 30 --out-json /tmp/opencode/code_eval.json
```

## Canonical run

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

`kontur_launch`:

- `pip install` `tokenizers==0.23.3`, `datasets==5.2.0`, `einops`, `pyyaml`, `flash-linear-attention==0.6.1`; `--skip-pip`; `--install-torch`. `torch`, `triton`, CUDA separate.
- `HF_TOKEN`; `HUGGING_FACE_HUB_TOKEN`; `OUT_DRIVE`; `KONTUR_HOME`; `HF_HOME`. `HF_TOKEN` not printed.
- Colab Drive; Kaggle/local; `--service`. `--repo-dir`, `--work-dir`, `--clone`, `--clone-dir`, `--repo-url`.
- Data. `--data-tokens`, `--sample-docs`, `--no-data`, `--no-rebuild-tokenizer`, `--force-tokenizer`, `--no-resume`.
- `shards`, `kontur_tok`, `out`. `tokens_total`, `--tokens-total`. `allow_neg_eigval=true`. `auto_resume`. `max_hours`. `stop_margin_minutes`. `ckpt_every_minutes`. `keep`. `stop_at`.
- `session-hours`; `stop-margin-minutes`. `stop_reason=time_budget`. `checkpoint_seconds`, `checkpoint_mb_per_s`, `checkpoint_bytes`, `S_norm_4k`.
- `resume_from`. `--no-auto-resume`. `checkpoint_corrupt`. `latest.pt` read if externally created; checked-in trainers write `ckpt_*.pt`.
- Re-run resumes; `max_hours` per session; `ckpt_every_minutes` shorter than session; split `tokens_total`; no background.

## Data

```bash
python colab_setup.py \
  --config data_streaming.yaml \
  --out-drive /content/drive/MyDrive/kontur \
  --tokens 1e10 \
  --sample-docs 200000
```

```bash
python src/data_report.py \
  --shards /path/to/shards \
  --holdout /path/to/holdout \
  --tokenizer /path/to/kontur-tok.json \
  --config data_streaming.yaml \
  --min-tokens 10000000000 \
  --contam-window 128
```

`data_report`: `tok_version`, `n_vocab`, `complete`, missing shards, per-category shares, `mix`, first shard text, contamination holdout→train 128-token windows sample, `min_tokens`. `save_every_docs`. `state`. `holdout`. Tokenizer mix separate; local smoke mix separate. `shards` append-only; `total_tokens` can grow.

## Pretrain

```bash
python src/train_phase2.py --config configs/kontur-0.3b.yaml
```

`tokens_total`, `seq_len`, `micro_batch`, `accum`, `warmup`, `lr`, `end_lr`, `b1`, `b2`, `weight_decay`, `grad_clip`, `amp_bf16`, `activation_checkpointing`, `seed`, `log_every`. `bitlinear`, `allow_neg_eigval`, `mup`.

Logs `event=start`, `event=log`, `event=checkpoint`, `event=done`, `loss`, `lr`, `grad_norm`, `tokens`, `step`, `tokens_per_sec`, `peak_mem_gb`, `S_norm`, `S_norm_4k`, `nparams`. `S_norm` orders-of-magnitude growth - stop + inspect GDN-2. CE only; `distillation="not_implemented_CE_only"`; `stable_gdn2="not_integrated"`.

Checkpoint `ckpt_*.pt`. `.tmp` + `os.replace` + `fsync`. `checkpoint_version`. `tok_version`, `n_vocab`, shard manifest, model shape. `step`, `tokens`, `shard_index`, `shard_offset`. Optimizer + RNG. `keep`. `ckpt_every_minutes`, `ckpt_every_steps`. `checkpoint`. `S_norm_4k`.

## SFT

```bash
python src/build_sft.py \
  --out /path/to/sft \
  --n-seeds 100 \
  --n-procedural 1000 \
  --holdout-frac 0.02

python src/train_sft.py --config configs/kontur-0.3b-sft.yaml
```

`build_sft`: 100 repo-authored + procedural; `rendered_telegraf`, `digest`, `n_rejected`, `rejected_sample`. `format`, `peek`, `patch`, `build`, `escape`, `dedup`. `verified_build`, `verified_tests`, `--require-verified`, `--include-unverified`, `--input-jsonl`. `procedural_examples` not externally verified. `render_system`, `render_user`, `render_tool_result`, `render_assistant`.

Telegraf `think`, `grep`, `peek`, `patch`, `build`, `tool_result`, `ok`, `error`. `escape_specials`. No raw reserved inside payload; no nesting. `peek` before `patch`. Patch `@@`, `-`, `+`, anchor. `FIM`.

SFT `resume_from` pretrain; `kontur_tok`, `tok_version`. `sft_data`, `sft_holdout`. `sft_train`, `sft_holdout`. `lr=3e-4`, `warmup`, `end_lr`, `epochs`, `tokens_total=1M`, `micro_batch`, `accum`, `seq_len`. `masked` assistant-only; `masked_tokens`, `masked_per_sec`, `eval_loss`, `eval_masked_tokens`, `eval_batches`. `auto_resume`, `max_hours`, `stop_at`, `stop_margin_minutes`, `ckpt_every_minutes`, `keep`. `resume_from` if output checkpoint absent. `bitlinear`, `STE shadow`, `allow_neg_eigval`. `SFT-лосс падает на 1M` only after real GPU + verified data + pretrain checkpoint. `build_sft` doesn't prove build/test.

## Evals + agent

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
  --build-timeout 60 \
  --out-json /path/to/agent_eval.json

python src/eval_code.py \
  --kontur-tok /path/to/kontur-tok.json \
  --ckpt /path/to/checkpoint.pt \
  --max-tasks 30 \
  --out-json /path/to/code_eval.json
```

`eval_agent`: `format_validity`, `patch_apply`, `build_ok`, `tests_pass`, `pass@1`, `turns`, `retries`, `n_tasks`. `eval_code`: `fim_exact_match`, `compile_rate`, `pass@1`. `eval_tasks`. `hidden`. `setup`. `tasks`. `sandbox`. `hidden tests immutable`.

Sandbox: safe relative, command allowlist, timeout, output caps, scrubbed env, kill. `bwrap` / `unshare`. No-network attempts; otherwise scrubbed-env + allowlist + timeout; external container may be required. `retry`. `transcript`.

```bash
python src/agent.py \
  --kontur-tok /path/to/kontur-tok.json \
  --ckpt /path/to/checkpoint.pt \
  --repo /tmp/opencode/demo-repo \
  --task "Inspect hello.c. Keep it unchanged if it already works." \
  --max-turns 8 \
  --transcript /path/to/demo_transcript.json
```

## Mini-run

Из корня:

```bash
python kontur-core/src/mini_run.py \
  --repo-dir . \
  --work-dir /tmp/opencode/kontur-mini \
  --pretrain-tokens 20M --sft-tokens 5M \
  --session-hours 11 --stop-margin-minutes 20

python kontur-core/src/mini_run.py --dry-run --pretrain-tokens 20M --sft-tokens 5M
```

`pretrain 20–50M`, `SFT 5–10M`, `A→B→C→D→E`. Fresh `WORK_DIR`. `reuse-data`, `reuse-pretrain`, `reuse-sft`. Outputs `kontur_mini_artifacts.zip`, `eval`, `agent_eval`, `code_eval`, `demo_transcript`, `kontur-tok`, checkpoint, `shards_manifest`, `holdout_manifest`, `data_report`, resolved configs. Real GPU run not verified. Checked-in `1740 tok/s`, `1157 tok/s`, CCU estimates are not measured Kontur.

## Recovery

- `tok_version mismatch`. Rebuild tokenizer + shards. `force-tokenizer`; no `no-rebuild-tokenizer`.
- `n_vocab`, `shard_manifest`, `n_vocab mismatch`.
- `checkpoint_corrupt`. `.tmp`. truncated/empty/incompatible checkpoint. `checkpoint_version`. `shape`. `tok_version`. `n_vocab`. `resume_from`. `auto_resume`. Try compatible older checkpoint; don't delete checkpoints.
- `required source ... failed`. `source_error`, `source_stop`, `source_exhausted`, `category_exhausted`, `shortfall`. `HF_TOKEN`. Gated. `sources`.
- OOM. `micro_batch`. `accum`. `activation_checkpointing`. `keep`. Kontur-3B cluster/sharding/8-bit optimizer.
- Checkpoint writing slow. `checkpoint_seconds`, `checkpoint_bytes`, `checkpoint_mb_per_s`. `fsync`. `os.replace`.
- Loss rising. `step`. `tokens`. `shard_index`. `shard_offset`. `tok_version`. `S_norm_4k`. `grad_norm`.
- Telegraf. `format`. `peek`. `patch`. `anchor`. `build`. `test`. `sandbox`. `retry`. Sandbox command rejected - check allowlist.
- `Drive`. `Kaggle`. `Colab`. `session`. `disconnect`. Re-run. `max-hours`. `stop-at`. `stop-margin`. `session-hours`. `keep`.
- `konturd`, `kontur-cli`, FSM, `.kstate`, RLVR, distillation, Stable-GDN2, hybrid+SWA, Kontur-3B - planned, not Kontur-0.3B recovery.

## Checked-in reports + targets

- `kontur-core/reports/phase1_gate.json` - proxy-gate `STE`, `BF16`, `S_norm`, `mup`; not trained Kontur.
- `kontur-core/reports/phase3_datasources.json`.
- `kontur-core/reports/phase5_telegraf_sft.json`.
- `kontur-core/reports/phase6_agent_eval.json`.
- `kontur-core/reports/phase7_mini_run.json`.
- No fabricated loss curve. Full Kontur curve needs real per-step log + checkpoint. Checked-in proxy `loss_first`, `loss_last`, `loss_avg_last10`, `loss_gap_last10`, `S_norm`.
- Targets, not current results: holdout CE/perplexity; FIM + дописывание; Telegraf validity ≥ 95%; patch applies ≥ 70%; 30 agent tasks; `pass@1`, `tests_pass`, `format_validity`, `patch_apply`, `build_ok`; mini + export + real GPU.
