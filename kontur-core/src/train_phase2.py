import argparse
import glob
import json
import math
import os
import re
import sys
import time
from datetime import datetime

import numpy as np
import torch

from fla.models.utils import Cache
from tokenizers import Tokenizer

from kontur_core import KonturCore
from bitlinear import apply_bitlinear
from mup import apply_muP_init, muP_param_groups
from checkpoint import save_checkpoint, load_checkpoint, load_shard_manifest, list_checkpoints, assert_tok_version_match
from kontur_tok import tok_version, VOCAB_SIZE

def _list_shards(shard_dir):
	shards = sorted(glob.glob(os.path.join(shard_dir, "shard_*.bin")))
	if not shards:
		raise FileNotFoundError("no shard_*.bin in %s" % shard_dir)
	return shards

def iterate_shards(shard_dir, seq_len, micro_batch, n_vocab, start_shard=0, start_offset=0):
	shards = _list_shards(shard_dir)
	block = seq_len * micro_batch
	for si in range(start_shard, len(shards)):
		arr = np.memmap(shards[si], dtype=np.uint16, mode="r")
		try:
			off = start_offset if si == start_shard else 0
			n = (arr.size - off - block - 1) // block
			for b in range(n):
				base = off + b * block
				win = arr[base:base + block + 1].astype(np.int64)
				if win.max(initial=0) >= n_vocab:
					raise ValueError("token id >= n_vocab in %s at %d" % (shards[si], base))
				inp = win[:block].reshape(micro_batch, seq_len)
				tgt = win[1:block + 1].reshape(micro_batch, seq_len)
				pos = base + block
				yield si, pos, inp, tgt
		finally:
			arr._mmap.close()

def _warmup_cosine(step, warmup, total, base_lr, end_lr):
	if step < warmup:
		return base_lr * (step + 1) / max(1, warmup)
	prog = (step - warmup) / max(1, total - warmup)
	prog = min(1.0, max(0.0, prog))
	return end_lr + 0.5 * (base_lr - end_lr) * (1.0 + math.cos(math.pi * prog))

_DURATION_RE = re.compile(r"^(\d+(?:\.\d+)?)([smhd]?)$", re.IGNORECASE)
_DURATION_UNITS = {"": 1.0, "s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0}

def _duration_seconds(value):
	value = str(value).strip().lower()
	m = _DURATION_RE.match(value)
	if not m:
		raise ValueError("bad duration %r; use 30s, 20m, 1h, 1d or seconds" % value)
	return float(m.group(1)) * _DURATION_UNITS[m.group(2)]

def _parse_stop_at(value, now=None):
	if value is None or str(value).strip() == "":
		return None
	v = str(value).strip()
	if v.lower() in ("none", "never", "false", "off"):
		return None
	try:
		return float(v)
	except ValueError:
		pass
	if v.startswith("+"):
		now = time.time() if now is None else now
		return now + _duration_seconds(v[1:])
	dt = datetime.fromisoformat(v.replace("Z", "+00:00"))
	if dt.tzinfo is None:
		dt = dt.replace(tzinfo=datetime.now().astimezone().tzinfo)
	return dt.timestamp()

def _session_deadline(args, start_time):
	deadlines = []
	if getattr(args, "max_hours", None):
		deadlines.append(start_time + float(args.max_hours) * 3600.0)
	if getattr(args, "stop_at", None):
		stop_at = _parse_stop_at(args.stop_at, now=start_time)
		if stop_at is not None:
			deadlines.append(stop_at)
	return min(deadlines) if deadlines else None

def _time_budget_reached(deadline, margin_seconds=0.0, now=None):
	if deadline is None:
		return False
	now = time.time() if now is None else now
	return now + margin_seconds >= deadline

def _state_norm(model, seq_len=4):
	if not model.blocks:
		return 0.0
	mixer = model.blocks[-1].mixer
	dev = next(model.parameters()).device
	seq = torch.zeros(1, seq_len, dtype=torch.long, device=dev)
	with torch.no_grad():
		h = model.emb(seq)
		for b in model.blocks:
			h = b(h)
		_, _, past = mixer(model.blocks[-1].norm1(h), use_cache=True, past_key_values=Cache())
	s = past[mixer.layer_idx]["recurrent_state"]
	return float(torch.linalg.vector_norm(s.float()).item())

def build_model(args, n_vocab):
	model = KonturCore(n_vocab=n_vocab, d_model=args.d_model, n_layers=args.n_layers, n_heads=args.n_heads, d_head=args.d_head, d_ff=args.d_ff, allow_neg_eigval=args.allow_neg_eigval)
	if args.bitlinear:
		apply_bitlinear(model)
	apply_muP_init(model, base_width=args.mup_base_width, base_d_ff=args.mup_base_d_ff)
	return model

def train(args):
	dev = "cuda" if torch.cuda.is_available() else "cpu"
	if dev != "cuda":
		raise RuntimeError("Kontur-Core GatedDeltaNet2 requires CUDA; no CPU fallback")
	torch.manual_seed(args.seed)

	tok = Tokenizer.from_file(args.kontur_tok)
	n_vocab = tok.get_vocab_size()
	version = tok_version(tok)
	shard_manifest = load_shard_manifest(args.shards)
	assert_tok_version_match(version, shard_manifest=shard_manifest, tokenizer_tok_version=version)
	if shard_manifest.get("n_vocab") != n_vocab:
		raise ValueError("n_vocab mismatch: shard %s vs tokenizer %s" % (shard_manifest.get("n_vocab"), n_vocab))

	model = build_model(args, n_vocab).to(dev)
	param_groups = muP_param_groups(model, args.lr, args.weight_decay, base_width=args.mup_base_width, base_d_ff=args.mup_base_d_ff)
	opt = torch.optim.AdamW(param_groups, betas=(args.b1, args.b2), weight_decay=0.0, foreach=False)

	os.makedirs(args.out, exist_ok=True)
	start_step = 0
	start_shard = 0
	start_offset = 0
	tokens_done = 0
	latest = os.path.join(args.out, "latest.pt")
	ckpts = list_checkpoints(args.out)
	resume_candidates = list(ckpts)
	if os.path.exists(latest):
		resume_candidates.append(latest)
	resume_meta = None
	resume_from = None
	if args.auto_resume and resume_candidates:
		for candidate in reversed(resume_candidates):
			try:
				meta = load_checkpoint(candidate, model, opt, map_location=dev, require_tok_version=True, tokenizer_tok_version=version, shard_manifest=shard_manifest)
				resume_meta = meta
				resume_from = candidate
				break
			except Exception as e:
				print(json.dumps({"event": "checkpoint_corrupt", "path": candidate, "error": str(e)[:500], "fallback": "older checkpoint"}, ensure_ascii=False), flush=True)
	elif getattr(args, "resume_from", None):
		meta = load_checkpoint(args.resume_from, model, None, map_location=dev, restore_rng=False, require_tok_version=True, tokenizer_tok_version=version, shard_manifest=shard_manifest)
		print(json.dumps({"event": "warm_start", "path": args.resume_from, "source_step": meta.get("step", 0), "tok_version": version[:12]}, ensure_ascii=False), flush=True)
	if resume_meta:
		start_step = resume_meta.get("step", 0)
		start_shard = resume_meta.get("shard_index", 0)
		start_offset = resume_meta.get("shard_offset", 0)
		tokens_done = resume_meta.get("tokens", 0)
		print(json.dumps({"event": "resume", "path": resume_from, "step": start_step, "shard_index": start_shard, "shard_offset": start_offset, "tokens": tokens_done}, ensure_ascii=False), flush=True)

	total_steps = max(1, int(args.tokens_total // (args.seq_len * args.micro_batch * args.accum)))
	nparams = sum(p.numel() for p in model.parameters())
	print(json.dumps({"event": "start", "nparams": nparams, "n_vocab": n_vocab, "tok_version": version[:12], "total_steps": total_steps, "resume_step": start_step, "resume_shard": start_shard, "device": dev, "amp_bf16": args.amp_bf16, "fp32_master": True, "fp32_adamw": True, "accumulation": args.accum, "activation_checkpointing": args.activation_checkpointing, "foreach": False, "distillation": "not_implemented_CE_only", "allow_neg_eigval": args.allow_neg_eigval, "stable_gdn2": "not_integrated", "session_deadline": _session_deadline(args, time.time()), "stop_margin_minutes": getattr(args, "stop_margin_minutes", 20.0), "checkpoint_verify": True}, ensure_ascii=False))

	data_iter = iterate_shards(args.shards, args.seq_len, args.micro_batch, n_vocab, start_shard=start_shard, start_offset=start_offset)

	def set_lr(lr):
		for group in opt.param_groups:
			group["lr"] = lr * group.get("scale", 1.0)

	step = start_step
	last_ckpt = time.time()
	t_start = time.time()
	t_session = t_start
	last_checkpoint_step = -1
	session_deadline = _session_deadline(args, t_session)
	margin_seconds = float(getattr(args, "stop_margin_minutes", 20.0)) * 60.0
	stop_reason = "done"
	n_tok_window = 0
	amp_dtype = torch.bfloat16 if args.amp_bf16 else torch.float32

	def maybe_checkpoint(force=False, reason="scheduled"):
		nonlocal last_ckpt, last_checkpoint_step
		now = time.time()
		due_minutes = args.ckpt_every_minutes > 0 and (now - last_ckpt) >= args.ckpt_every_minutes * 60
		due_steps = args.ckpt_every_steps > 0 and step % args.ckpt_every_steps == 0
		if not (force or due_minutes or due_steps):
			return
		if force and last_checkpoint_step == step:
			return
		path = os.path.join(args.out, "ckpt_%08d.pt" % step)
		save_t0 = time.time()
		save_checkpoint(path, model, opt, step=step, shard_index=cur_shard, shard_offset=cur_offset, tokens=tokens_done, tok_version=version, config=vars(args), mup="muP-width-v2")
		checkpoint_dt = time.time() - save_t0
		try:
			checkpoint_bytes = os.path.getsize(path)
		except OSError:
			checkpoint_bytes = 0
		norm_t0 = time.time()
		s_norm = _state_norm(model, 4096)
		norm_dt = time.time() - norm_t0
		files = list_checkpoints(args.out)
		keep = max(1, args.keep)
		while len(files) > keep:
			os.remove(files.pop(0))
		last_ckpt = now
		last_checkpoint_step = step
		print(json.dumps({"event": "checkpoint", "step": step, "tokens": tokens_done, "path": path, "tok_version": version[:12], "S_norm_4k": s_norm, "reason": reason, "checkpoint_bytes": checkpoint_bytes, "checkpoint_seconds": round(checkpoint_dt, 3), "checkpoint_mb_per_s": round((checkpoint_bytes / 1e6) / max(1e-6, checkpoint_dt), 3), "s_norm_seconds": round(norm_dt, 3), "wall_seconds": round(time.time() - t_session, 3), "keep": keep}, ensure_ascii=False), flush=True)

	cur_shard = start_shard
	cur_offset = start_offset
	model.train()
	while step < total_steps:
		if _time_budget_reached(session_deadline, margin_seconds):
			stop_reason = "time_budget"
			break
		lr = _warmup_cosine(step, args.warmup, total_steps, args.lr, args.end_lr)
		set_lr(lr)
		opt.zero_grad(set_to_none=True)
		loss_val = 0.0
		n_micro = 0
		for micro in range(args.accum):
			try:
				si, pos, inp_np, tgt_np = next(data_iter)
			except StopIteration:
				data_iter = iterate_shards(args.shards, args.seq_len, args.micro_batch, n_vocab, start_shard=0, start_offset=0)
				si, pos, inp_np, tgt_np = next(data_iter)
			cur_shard = si
			cur_offset = pos
			inp = torch.tensor(inp_np, device=dev)
			tgt = torch.tensor(tgt_np, device=dev)
			with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=args.amp_bf16):
				logits = model(inp, use_checkpoint=args.activation_checkpointing)
				loss = torch.nn.functional.cross_entropy(logits.float().reshape(-1, n_vocab), tgt.reshape(-1))
			(loss / args.accum).backward()
			loss_val += loss.item()
			n_micro += 1
			tokens_done += inp.numel()
			n_tok_window += inp.numel()
		grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
		opt.step()
		step += 1
		maybe_checkpoint(reason="scheduled")
	
		if step % args.log_every == 0:
			dt = max(1e-6, time.time() - t_start)
			print(json.dumps({"event": "log", "step": step, "loss": loss_val / max(1, n_micro), "lr": lr, "grad_norm": float(grad_norm), "tokens": tokens_done, "tokens_per_sec": n_tok_window / dt, "S_norm": _state_norm(model), "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3)}))
			t_start = time.time()
			n_tok_window = 0

	maybe_checkpoint(force=True, reason=stop_reason)
	print(json.dumps({"event": "done", "step": step, "tokens": tokens_done, "tok_version": version[:12], "stop_reason": stop_reason, "steps_remaining": max(0, total_steps - step), "wall_seconds": round(time.time() - t_session, 3), "session_deadline": session_deadline, "margin_seconds": margin_seconds}, ensure_ascii=False), flush=True)

def _offline_dry_run(work):
	work = os.path.abspath(work)
	os.makedirs(work, exist_ok=True)
	shard_dir = os.path.join(work, "shards")
	os.makedirs(shard_dir, exist_ok=True)
	n_vocab = 32768
	rng = np.random.default_rng(0)
	arr = rng.integers(0, n_vocab, size=8192, dtype=np.uint16)
	arr.tofile(os.path.join(shard_dir, "shard_00000.bin"))
	manifest = {"n_vocab": n_vocab, "tok_version": "dry", "dtype": "uint16", "n_shards": 1, "total_tokens": int(arr.size), "special_total": 64, "shard_tokens": int(arr.size), "shards": ["shard_00000.bin"]}
	with open(os.path.join(shard_dir, "manifest.json"), "w", encoding="utf-8") as f:
		json.dump(manifest, f)

	class A:
		pass

	a = A()
	a.kontur_tok = None
	a.d_model = 64
	a.n_layers = 2
	a.n_heads = 2
	a.d_head = 32
	a.d_ff = 128
	a.allow_neg_eigval = False
	a.bitlinear = True
	a.n_vocab = n_vocab
	a.lr = 3e-3
	a.b1 = 0.9
	a.b2 = 0.95
	a.weight_decay = 0.0
	a.mup_base_width = a.d_model
	a.mup_base_d_ff = a.d_ff
	a.out = os.path.join(work, "ckpt")
	a.auto_resume = True
	a.shards = shard_dir
	a.tokens_total = 8 * 32 * 1 * 3
	a.seq_len = 32
	a.micro_batch = 1
	a.accum = 1
	a.warmup = 1
	a.end_lr = 0.0
	a.ckpt_every_minutes = 0
	a.ckpt_every_steps = 0
	a.keep = 1
	a.amp_bf16 = True
	a.activation_checkpointing = True
	a.grad_clip = 1.0
	a.log_every = 1
	a.seed = 0

	dev = "cuda" if torch.cuda.is_available() else "cpu"
	if dev != "cuda":
		raise RuntimeError("CUDA required for GatedDeltaNet2")
	torch.manual_seed(0)
	model = KonturCore(n_vocab=n_vocab, d_model=a.d_model, n_layers=a.n_layers, n_heads=a.n_heads, d_head=a.d_head, d_ff=a.d_ff)
	apply_bitlinear(model)
	apply_muP_init(model, base_width=a.mup_base_width, base_d_ff=a.mup_base_d_ff)
	model = model.to(dev)
	opt = torch.optim.AdamW(muP_param_groups(model, a.lr, a.weight_decay, base_width=a.mup_base_width, base_d_ff=a.mup_base_d_ff), betas=(a.b1, a.b2), foreach=False)
	os.makedirs(a.out, exist_ok=True)
	di = iterate_shards(shard_dir, a.seq_len, a.micro_batch, n_vocab)
	step = 0
	while step < 3:
		opt.zero_grad(set_to_none=True)
		si, pos, inp_np, tgt_np = next(di)
		inp = torch.tensor(inp_np, device=dev)
		tgt = torch.tensor(tgt_np, device=dev)
		with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True):
			logits = model(inp, use_checkpoint=True)
			loss = torch.nn.functional.cross_entropy(logits.float().reshape(-1, n_vocab), tgt.reshape(-1))
		loss.backward()
		torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
		opt.step()
		step += 1
	latest = os.path.join(a.out, "latest.pt")
	save_checkpoint(latest, model, opt, step=step, tok_version="dry", config={}, mup="muP-lite")
	m2 = KonturCore(n_vocab=n_vocab, d_model=a.d_model, n_layers=a.n_layers, n_heads=a.n_heads, d_head=a.d_head, d_ff=a.d_ff).to(dev)
	apply_bitlinear(m2)
	meta = load_checkpoint(latest, m2, require_tok_version=True, tokenizer_tok_version="dry")
	print(json.dumps({"dry_run": True, "steps": step, "resume_meta_step": meta.get("step"), "S_norm": _state_norm(model), "n_vocab": n_vocab}, ensure_ascii=False))

def _load_config(path):
	import yaml
	with open(path, "r", encoding="utf-8") as f:
		return yaml.safe_load(f) or {}

def main():
	pre = argparse.ArgumentParser(add_help=False)
	pre.add_argument("--config", default=None)
	pre_args, _ = pre.parse_known_args()
	ap = argparse.ArgumentParser(prog="kontur-train-phase2")
	ap.add_argument("--config", default=None)
	ap.add_argument("--dry-run", action="store_true")
	ap.add_argument("--work", default="/tmp/opencode/kontur-phase2-dryrun")
	ap.add_argument("--kontur-tok", default=None)
	ap.add_argument("--shards", default=None)
	ap.add_argument("--out", default="/content/drive/MyDrive/kontur/ckpt")
	ap.add_argument("--n-vocab", type=int, default=VOCAB_SIZE)
	ap.add_argument("--d-model", type=int, default=3072)
	ap.add_argument("--n-layers", type=int, default=32)
	ap.add_argument("--n-heads", type=int, default=24)
	ap.add_argument("--d-head", type=int, default=128)
	ap.add_argument("--d-ff", type=int, default=5120)
	ap.add_argument("--mup-base-width", type=int, default=768)
	ap.add_argument("--mup-base-d-ff", type=int, default=1664)
	ap.add_argument("--bitlinear", action="store_true", default=True)
	ap.add_argument("--no-bitlinear", dest="bitlinear", action="store_false")
	ap.add_argument("--allow-neg-eigval", action="store_true")
	ap.add_argument("--tokens-total", type=float, default=70e9)
	ap.add_argument("--seq-len", type=int, default=4096)
	ap.add_argument("--micro-batch", type=int, default=1)
	ap.add_argument("--accum", type=int, default=8)
	ap.add_argument("--lr", type=float, default=3e-3)
	ap.add_argument("--end-lr", type=float, default=0.0)
	ap.add_argument("--warmup", type=int, default=200)
	ap.add_argument("--b1", type=float, default=0.9)
	ap.add_argument("--b2", type=float, default=0.95)
	ap.add_argument("--weight-decay", type=float, default=0.1)
	ap.add_argument("--grad-clip", type=float, default=1.0)
	ap.add_argument("--amp-bf16", action="store_true", default=True)
	ap.add_argument("--no-amp", dest="amp_bf16", action="store_false")
	ap.add_argument("--activation-checkpointing", action="store_true", default=True)
	ap.add_argument("--no-checkpointing", dest="activation_checkpointing", action="store_false")
	ap.add_argument("--ckpt-every-minutes", type=float, default=12.0)
	ap.add_argument("--ckpt-every-steps", type=int, default=0)
	ap.add_argument("--keep", type=int, default=2)
	ap.add_argument("--auto-resume", action="store_true", default=True)
	ap.add_argument("--no-auto-resume", dest="auto_resume", action="store_false")
	ap.add_argument("--resume-from", default=None)
	ap.add_argument("--max-hours", type=float, default=None)
	ap.add_argument("--stop-at", default=None)
	ap.add_argument("--stop-margin-minutes", type=float, default=20.0)
	ap.add_argument("--log-every", type=int, default=10)
	ap.add_argument("--seed", type=int, default=0)
	if pre_args.config:
		cfg = _load_config(pre_args.config)
		known = {a.dest for a in ap._actions}
		defaults = {k.replace("-", "_"): v for k, v in cfg.items() if k.replace("-", "_") in known}
		ap.set_defaults(**defaults)
	args = ap.parse_args()

	if args.dry_run:
		_offline_dry_run(args.work)
		return

	if not args.kontur_tok or not args.shards:
		raise SystemExit("--kontur-tok and --shards are required (or use --dry-run)")
	train(args)

if __name__ == "__main__":
	main()
