import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

def repo_root(value=None):
	if value:
		return Path(value).expanduser().resolve()
	p = Path(__file__).resolve()
	return p.parent.parent.parent if p.parent.name == "src" else p.parent

def core_dir(repo_dir=None):
	root = repo_root(repo_dir)
	return root / "kontur-core" if (root / "kontur-core").is_dir() else root

def token_count(value):
	if isinstance(value, str):
		v = value.strip().replace("_", "").lower()
		multipliers = {"k": 1_000, "m": 1_000_000, "b": 1_000_000_000, "g": 1_000_000_000}
		if v and v[-1] in multipliers:
			return int(float(v[:-1]) * multipliers[v[-1]])
		return int(float(v))
	return int(value)

def estimate_hours(tokens, tokens_per_second):
	tokens = float(tokens)
	tokens_per_second = float(tokens_per_second)
	if tokens_per_second <= 0:
		return None
	return tokens / tokens_per_second / 3600.0

def _pretrain_checkpoint(work_dir):
	ckpt_dir = Path(work_dir) / "ckpt"
	ckpts = sorted(ckpt_dir.glob("ckpt_*.pt")) if ckpt_dir.is_dir() else []
	if ckpts:
		return ckpts[-1]
	latest = ckpt_dir / "latest.pt"
	if latest.exists():
		return latest
	return ckpts[-1] if ckpts else latest

def _sft_checkpoint(work_dir):
	ckpt_dir = Path(work_dir) / "sft_ckpt"
	ckpts = sorted(ckpt_dir.glob("ckpt_*.pt")) if ckpt_dir.is_dir() else []
	if ckpts:
		return ckpts[-1]
	latest = ckpt_dir / "latest.pt"
	if latest.exists():
		return latest
	return ckpts[-1] if ckpts else latest

def build_commands(repo_dir, work_dir, pretrain_tokens=20_000_000, sft_tokens=5_000_000, session_hours=11.0, stop_margin_minutes=20.0, data_tokens=None, skip_pip=True, service="auto"):
	root = repo_root(repo_dir)
	core = core_dir(repo_dir)
	work_dir = Path(work_dir).expanduser().resolve()
	launch = core / "kontur_launch.py"
	data_tokens = pretrain_tokens if data_tokens is None else data_tokens
	pretrain_ckpt = _pretrain_checkpoint(work_dir)
	sft_ckpt = _sft_checkpoint(work_dir)
	sft_dir = work_dir / "sft"
	sft_dir.mkdir(parents=True, exist_ok=True)
	pip_flag = ["--skip-pip"] if skip_pip else []
	base = [sys.executable, str(launch), "--repo-dir", str(root), "--work-dir", str(work_dir), "--service", service, "--session-hours", str(session_hours), "--stop-margin-minutes", str(stop_margin_minutes), *pip_flag]
	kontur_tok = work_dir / "kontur-tok.json"
	sft_cfg = work_dir / "kontur-0.3b-sft.mini.yaml"
	return {
		"root": root,
		"core": core,
		"work_dir": work_dir,
		"sft_cfg": sft_cfg,
		"kontur_tok": kontur_tok,
		"pretrain_checkpoint": pretrain_ckpt,
		"sft_checkpoint": sft_ckpt,
		"commands": {
			"A_data": base + ["--no-train", "--data-tokens", str(data_tokens)],
			"B_pretrain": base + ["--no-data", "--tokens-total", str(pretrain_tokens)],
			"C_build_sft": [sys.executable, str(core / "src" / "build_sft.py"), "--out", str(sft_dir), "--n-seeds", "100", "--n-procedural", "1000", "--holdout-frac", "0.02"],
			"C_train_sft": [sys.executable, str(core / "src" / "train_sft.py"), "--config", str(sft_cfg)],
			"D_eval": [
				[sys.executable, str(core / "src" / "eval.py"), "--kontur-tok", str(kontur_tok), "--shards", str(work_dir / "shards"), "--holdout", str(work_dir / "holdout"), "--out", str(work_dir / "ckpt"), "--max-batches", "32", "--gen-tokens", "64", "--out-json", str(work_dir / "eval.json")],
				[sys.executable, str(core / "src" / "eval_agent.py"), "--kontur-tok", str(kontur_tok), "--ckpt", str(sft_ckpt), "--tasks", str(core / "eval_tasks"), "--max-tasks", "30", "--out-json", str(work_dir / "agent_eval.json")],
				[sys.executable, str(core / "src" / "eval_code.py"), "--kontur-tok", str(kontur_tok), "--ckpt", str(sft_ckpt), "--max-tasks", "30", "--out-json", str(work_dir / "code_eval.json")],
			],
			"E_demo": [sys.executable, str(core / "src" / "agent.py"), "--kontur-tok", str(kontur_tok), "--ckpt", str(sft_ckpt), "--repo", str(work_dir / "demo_repo"), "--task", "Inspect hello.c and run a build if useful. Keep it unchanged if it already works.", "--max-turns", "8", "--transcript", str(work_dir / "demo_transcript.json")],
		},
	}

def _write_sft_config(core, work_dir, sft_tokens, session_hours, stop_margin_minutes, resume_from):
	import yaml
	with open(core / "configs" / "kontur-0.3b-sft.yaml", encoding="utf-8") as f:
		cfg = yaml.safe_load(f) or {}
	sft_dir = Path(work_dir) / "sft"
	cfg.update({
		"kontur_tok": str(Path(work_dir) / "kontur-tok.json"),
		"sft_data": str(sft_dir / "sft_train.jsonl"),
		"sft_holdout": str(sft_dir / "sft_holdout.jsonl"),
		"out": str(Path(work_dir) / "sft_ckpt"),
		"resume_from": str(resume_from),
		"tokens_total": sft_tokens,
		"max_hours": session_hours,
		"stop_margin_minutes": stop_margin_minutes,
		"micro_batch": 1,
		"accum": 8,
	})
	path = Path(work_dir) / "kontur-0.3b-sft.mini.yaml"
	with open(path, "w", encoding="utf-8") as f:
		yaml.safe_dump(cfg, f, allow_unicode=True)
	return path

def _prepare_demo(work_dir):
	demo = Path(work_dir) / "demo_repo"
	demo.mkdir(parents=True, exist_ok=True)
	hello = demo / "hello.c"
	if not hello.exists():
		hello.write_text('#include <stdio.h>\nint main(void) { printf("hi\\n"); return 0; }\n', encoding="utf-8")
	return demo

def _export(work_dir, repo_dir=None):
	work_dir = Path(work_dir)
	export = work_dir / "export"
	export.mkdir(parents=True, exist_ok=True)
	for name in ("kontur-tok.json", "kontur-0.3b.resolved.yaml", "kontur-0.3b-sft.mini.yaml", "eval.json", "agent_eval.json", "code_eval.json", "demo_transcript.json", "data_report.json"):
		src = work_dir / name
		if src.exists():
			shutil.copy2(src, export / name)
	shards_manifest = work_dir / "shards" / "manifest.json"
	if shards_manifest.exists():
		shutil.copy2(shards_manifest, export / "shards_manifest.json")
	holdout_manifest = work_dir / "holdout" / "manifest.json"
	if holdout_manifest.exists():
		shutil.copy2(holdout_manifest, export / "holdout_manifest.json")
	sft_checkpoint = _sft_checkpoint(work_dir)
	if sft_checkpoint.exists():
		shutil.copy2(sft_checkpoint, export / "sft_checkpoint.pt")
	pretrain_checkpoint = _pretrain_checkpoint(work_dir)
	if pretrain_checkpoint.exists():
		shutil.copy2(pretrain_checkpoint, export / "pretrain_checkpoint.pt")
	archive = shutil.make_archive(str(work_dir / "kontur_mini_artifacts"), "zip", export)
	return archive

def run_mini(repo_dir=None, work_dir=None, pretrain_tokens=20_000_000, sft_tokens=5_000_000, session_hours=11.0, stop_margin_minutes=20.0, data_tokens=None, skip_pip=True, install_torch=False, service="auto", runner=None, dry_run=False, reuse_data=False, reuse_pretrain=False, reuse_sft=False):
	root = repo_root(repo_dir)
	core = core_dir(repo_dir)
	work_dir = Path(work_dir or (root / ".kontur-mini")).expanduser().resolve()
	work_dir.mkdir(parents=True, exist_ok=True)
	pretrain_tokens = token_count(pretrain_tokens)
	sft_tokens = token_count(sft_tokens)
	plan = build_commands(root, work_dir, pretrain_tokens=pretrain_tokens, sft_tokens=sft_tokens, session_hours=session_hours, stop_margin_minutes=stop_margin_minutes, data_tokens=data_tokens, skip_pip=skip_pip, service=service)
	estimate = {
		"pretrain_tokens": pretrain_tokens,
		"sft_tokens": sft_tokens,
		"pretrain_hours_at_1740_tok_s": estimate_hours(pretrain_tokens, 1740),
		"pretrain_hours_at_1157_tok_s": estimate_hours(pretrain_tokens, 1157),
		"sft_hours_at_1740_tok_s": estimate_hours(sft_tokens, 1740),
		"ccu_estimate_pretrain_at_1740": estimate_hours(pretrain_tokens, 1740),
	}
	if dry_run:
		report = {"event": "mini_run_dry_run", "commands": plan["commands"], "estimate": estimate, "work_dir": str(work_dir)}
		print(json.dumps(report, ensure_ascii=False, indent=2))
		return report
	if not skip_pip:
		from kontur_launch import pip_install
		pip_install(skip=False, install_torch=install_torch)
	runner = runner or subprocess.check_call
	if not reuse_data:
		runner(plan["commands"]["A_data"], cwd=str(core))
	if not reuse_pretrain:
		runner(plan["commands"]["B_pretrain"], cwd=str(core))
	if not reuse_sft:
		runner(plan["commands"]["C_build_sft"], cwd=str(core))
	sft_cfg = _write_sft_config(core, work_dir, sft_tokens, session_hours, stop_margin_minutes, _pretrain_checkpoint(work_dir))
	plan["commands"]["C_train_sft"] = [sys.executable, str(core / "src" / "train_sft.py"), "--config", str(sft_cfg), "--max-hours", str(session_hours), "--stop-margin-minutes", str(stop_margin_minutes)]
	if not reuse_sft:
		runner(plan["commands"]["C_train_sft"], cwd=str(core))
	sft_ckpt = _sft_checkpoint(work_dir)
	pretrain_ckpt = _pretrain_checkpoint(work_dir)
	for cmd in plan["commands"]["D_eval"]:
		i = 1
		while i < len(cmd):
			if cmd[i] in ("--ckpt",):
				cmd[i + 1] = str(sft_ckpt)
				i += 2
				continue
			if cmd[i] in ("--out",):
				i += 2
				continue
			i += 1
		runner(cmd, cwd=str(core))
	demo = _prepare_demo(work_dir)
	demo_cmd = list(plan["commands"]["E_demo"])
	for i, val in enumerate(demo_cmd):
		if val == str(work_dir / "demo_repo"):
			demo_cmd[i] = str(demo)
	for i, val in enumerate(demo_cmd):
		if val == str(plan["sft_checkpoint"]):
			demo_cmd[i] = str(sft_ckpt)
	runner(demo_cmd, cwd=str(core))
	archive = _export(work_dir, root)
	report = {"event": "mini_run_done", "work_dir": str(work_dir), "pretrain_checkpoint": str(pretrain_ckpt), "sft_checkpoint": str(sft_ckpt), "eval": str(work_dir / "eval.json"), "agent_eval": str(work_dir / "agent_eval.json"), "code_eval": str(work_dir / "code_eval.json"), "demo_transcript": str(work_dir / "demo_transcript.json"), "export_zip": archive, "estimate": estimate}
	print(json.dumps(report, ensure_ascii=False, indent=2))
	return report

def main():
	ap = argparse.ArgumentParser(prog="kontur-mini-run")
	ap.add_argument("--repo-dir", default=None)
	ap.add_argument("--work-dir", default=None)
	ap.add_argument("--pretrain-tokens", default=20_000_000, type=token_count)
	ap.add_argument("--sft-tokens", default=5_000_000, type=token_count)
	ap.add_argument("--data-tokens", default=None, type=token_count)
	ap.add_argument("--session-hours", type=float, default=11.0)
	ap.add_argument("--stop-margin-minutes", type=float, default=20.0)
	ap.add_argument("--skip-pip", action="store_true", default=True)
	ap.add_argument("--no-skip-pip", dest="skip_pip", action="store_false")
	ap.add_argument("--install-torch", action="store_true")
	ap.add_argument("--service", choices=("auto", "colab", "local"), default="auto")
	ap.add_argument("--dry-run", action="store_true")
	ap.add_argument("--reuse-data", action="store_true")
	ap.add_argument("--reuse-pretrain", action="store_true")
	ap.add_argument("--reuse-sft", action="store_true")
	args = ap.parse_args()
	run_mini(args.repo_dir, args.work_dir, pretrain_tokens=args.pretrain_tokens, sft_tokens=args.sft_tokens, session_hours=args.session_hours, stop_margin_minutes=args.stop_margin_minutes, data_tokens=args.data_tokens, skip_pip=args.skip_pip, install_torch=args.install_torch, service=args.service, dry_run=args.dry_run, reuse_data=args.reuse_data, reuse_pretrain=args.reuse_pretrain, reuse_sft=args.reuse_sft)

if __name__ == "__main__":
	main()
