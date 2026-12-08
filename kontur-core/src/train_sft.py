import argparse
import json
import math
import os
import time
from datetime import datetime

import numpy as np
import torch

from bitlinear import apply_bitlinear
from checkpoint import list_checkpoints, load_checkpoint, save_checkpoint
from kontur_core import KonturCore
from kontur_tok import tok_version
from mup import apply_muP_init, muP_param_groups
from telegraf import render_sft_example_tokens
from train_phase2 import _session_deadline, _time_budget_reached, _warmup_cosine, build_model

def _messages_from_rendered_telegraf(text):
	return [{"role": "assistant", "content": text}]

def _read_jsonl(path):
	if not path or not os.path.exists(path):
		return []
	with open(path, encoding="utf-8") as f:
		return [json.loads(line) for line in f if line.strip()]

def _render_one(example, tok):
	messages = example.get("messages")
	if not messages and example.get("rendered_telegraf"):
		messages = _messages_from_rendered_telegraf(example["rendered_telegraf"])
	if not messages:
		raise ValueError("SFT example lacks messages")
	return render_sft_example_tokens(messages, tok, include_system=True, check_peek_before_patch=True)

def iter_packed_sft(jsonl_path, tok, seq_len, micro_batch, n_vocab, epochs=1, start_block=0, pad_id=None, eos_id=None, cycle=True):
	examples = _read_jsonl(jsonl_path)
	if not examples:
		raise FileNotFoundError("no SFT examples in %s" % jsonl_path)
	pad = 0 if pad_id is None else int(pad_id)
	all_ids = []
	all_mask = []
	for _ in range(max(1, int(epochs))):
		for ex in examples:
			ids, mask = _render_one(ex, tok)
			ids = [int(x) for x in ids]
			mask = [int(bool(x)) for x in mask]
			if max(ids, default=0) >= n_vocab:
				raise ValueError("token id >= n_vocab in SFT")
			all_ids.extend(ids)
			all_mask.extend(mask)
			if eos_id is not None and ids[-1] != eos_id:
				all_ids.append(int(eos_id))
				all_mask.append(1)
	blocks = []
	i = 0
	while i + 1 < len(all_ids):
		chunk_ids = all_ids[i:i + seq_len + 1]
		chunk_mask = all_mask[i:i + seq_len + 1]
		need = seq_len + 1 - len(chunk_ids)
		if need > 0:
			if i + len(chunk_ids) >= len(all_ids) and not cycle:
				break
			chunk_ids.extend([pad] * need)
			chunk_mask.extend([0] * need)
		blocks.append((chunk_ids, chunk_mask))
		i += seq_len
	for si, block in enumerate(blocks):
		yield si, block[0], block[1]

def packed_batches(jsonl_path, tok, seq_len, micro_batch, n_vocab, **kw):
	blocks = list(iter_packed_sft(jsonl_path, tok, seq_len, micro_batch, n_vocab, **kw))
	batch = []
	for si, ids, mask in blocks:
		inp = ids[:seq_len]
		tgt = ids[1:seq_len + 1]
		tgt_mask = mask[1:seq_len + 1]
		batch.append((inp, tgt, tgt_mask))
		if len(batch) >= micro_batch:
			yield batch
			batch = []
	if batch:
		yield batch

def _batch_tensors(batch, seq_len, device):
	inp = torch.tensor([b[0] for b in batch], dtype=torch.long, device=device)
	tgt = torch.tensor([b[1] for b in batch], dtype=torch.long, device=device)
	mask = torch.tensor([b[2] for b in batch], dtype=torch.float32, device=device)
	return inp, tgt, mask

def _masked_loss(logits, tgt, mask, n_vocab):
	per_token = torch.nn.functional.cross_entropy(logits.float().reshape(-1, n_vocab), tgt.reshape(-1), reduction="none").reshape(tgt.shape)
	denom = mask.sum().clamp(min=1.0)
	loss = (per_token * mask).sum() / denom
	return loss, int(mask.sum().item())

def _evaluate(model, batches, n_vocab, max_batches, device, amp_dtype, amp_bf16, seq_len):
	model.eval()
	total_loss = 0.0
	total_tokens = 0
	total_masked = 0
	n = 0
	with torch.no_grad():
		for batch in batches:
			if n >= max_batches:
				break
			inp, tgt, mask = _batch_tensors(batch, seq_len, device)
			with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=amp_bf16):
				logits = model(inp, use_checkpoint=False)
			loss, masked = _masked_loss(logits, tgt, mask, n_vocab)
			total_loss += float(loss.item()) * max(1, masked)
			total_tokens += inp.numel()
			total_masked += masked
			n += 1
	model.train()
	denom = max(1, total_masked)
	return {"eval_loss": total_loss / denom, "eval_tokens": total_tokens, "eval_masked_tokens": total_masked, "eval_batches": n}

def train(args):
	dev = "cuda" if torch.cuda.is_available() else "cpu"
	if dev != "cuda":
		raise RuntimeError("Kontur-Core GatedDeltaNet2 requires CUDA; no CPU fallback")
	torch.manual_seed(args.seed)

	from tokenizers import Tokenizer
	tok = Tokenizer.from_file(args.kontur_tok)
	n_vocab = tok.get_vocab_size()
	version = tok_version(tok)
	eos_id = tok.token_to_id("<|eos|>")
	pad_id = tok.token_to_id("<|pad|>") or 0

	class ModelArgs: pass
	model_args = ModelArgs()
	for k in ("d_model", "n_layers", "n_heads", "d_head", "d_ff", "mup_base_width", "mup_base_d_ff", "bitlinear", "allow_neg_eigval"):
		setattr(model_args, k, getattr(args, k))
	model = build_model(model_args, n_vocab).to(dev)

	param_groups = muP_param_groups(model, args.lr, args.weight_decay, base_width=args.mup_base_width, base_d_ff=args.mup_base_d_ff)
	opt = torch.optim.AdamW(param_groups, betas=(args.b1, args.b2), weight_decay=0.0, foreach=False)
	for group in param_groups:
		group["weight_decay"] = args.weight_decay if args.use_wd else 0.0

	os.makedirs(args.out, exist_ok=True)
	start_step = 0
	tokens_done = 0
	latest = os.path.join(args.out, "latest.pt")
	resume_candidates = list(list_checkpoints(args.out))
	if os.path.exists(latest):
		resume_candidates.append(latest)
	resume_meta = None
	if args.auto_resume and resume_candidates:
		for candidate in reversed(resume_candidates):
			try:
				meta = load_checkpoint(candidate, model, opt, map_location=dev, restore_rng=True, require_tok_version=True, tokenizer_tok_version=version)
				resume_meta = meta
				print(json.dumps({"event": "sft_resume", "path": candidate, "step": meta.get("step", 0)}, ensure_ascii=False), flush=True)
				break
			except Exception as e:
				print(json.dumps({"event": "checkpoint_corrupt", "path": candidate, "error": str(e)[:300], "fallback": "older checkpoint"}, ensure_ascii=False), flush=True)
	elif args.resume_from:
		meta = load_checkpoint(args.resume_from, model, None, map_location=dev, restore_rng=False, require_tok_version=True, tokenizer_tok_version=version)
		print(json.dumps({"event": "sft_warm_start", "path": args.resume_from, "source_step": meta.get("step", 0), "tok_version": version[:12]}, ensure_ascii=False), flush=True)
	if resume_meta:
		start_step = int(resume_meta.get("step", 0))
		tokens_done = int(resume_meta.get("tokens", 0))

	sft_tokens_total = int(args.tokens_total)
	steps_per_epoch = None
	seq_blocks = list(iter_packed_sft(args.sft_data, tok, args.seq_len, args.micro_batch, n_vocab, epochs=args.epochs, pad_id=pad_id, eos_id=eos_id))
	n_blocks = len(seq_blocks)
	n_batches = max(1, n_blocks // max(1, args.micro_batch))
	total_steps = max(1, sft_tokens_total // (args.seq_len * args.micro_batch * args.accum)) if sft_tokens_total > 0 else max(1, args.epochs * n_batches // max(1, args.accum))
	if args.epochs and not sft_tokens_total:
		total_steps = max(1, args.epochs * n_batches // max(1, args.accum))
	total_steps = max(1, total_steps)

	def batches(start=0):
		b = []
		emitted = 0
		for si, ids, mask in seq_blocks:
			if emitted < start:
				emitted += 1
				continue
			inp = ids[:args.seq_len]
			tgt = ids[1:args.seq_len + 1]
			tgt_mask = mask[1:args.seq_len + 1]
			b.append((inp, tgt, tgt_mask))
			emitted += 1
			if len(b) >= args.micro_batch:
				yield b
				b = []
		if b:
			yield b

	data_iter = iter(batches())
	def next_batch():
		nonlocal data_iter
		try:
			return next(data_iter)
		except StopIteration:
			data_iter = iter(batches())
			return next(data_iter)

	print(json.dumps({"event": "sft_start", "nparams": sum(p.numel() for p in model.parameters()), "tok_version": version[:12], "n_vocab": n_vocab, "total_steps": total_steps, "n_blocks": n_blocks, "resume_step": start_step, "masked": "assistant-only", "packing_seq_len": args.seq_len, "sft_data": args.sft_data, "holdout": args.sft_holdout, "lr": args.lr, "max_hours": getattr(args, "max_hours", None)}, ensure_ascii=False), flush=True)

	def set_lr(lr):
		for group in opt.param_groups:
			group["lr"] = lr * group.get("scale", 1.0)

	step = start_step
	t_start = time.time()
	t_session = t_start
	session_deadline = _session_deadline(args, t_session)
	margin_seconds = float(getattr(args, "stop_margin_minutes", 20.0)) * 60.0
	last_ckpt = time.time()
	last_checkpoint_step = -1
	stop_reason = "done"
	amp_dtype = torch.bfloat16 if args.amp_bf16 else torch.float32
	n_tok_window = 0
	n_masked_window = 0

	def checkpoint(force=False, reason="scheduled"):
		nonlocal last_ckpt, last_checkpoint_step
		if not force:
			due = args.ckpt_every_minutes > 0 and (time.time() - last_ckpt) >= args.ckpt_every_minutes * 60
			if not due:
				return
		if force and last_checkpoint_step == step:
			return
		path = os.path.join(args.out, "ckpt_%08d.pt" % step)
		save_checkpoint(path, model, opt, step=step, shard_index=0, shard_offset=0, tokens=tokens_done, tok_version=version, config=vars(args), mup="muP-width-v2-sft")
		files = list_checkpoints(args.out)
		keep = max(1, args.keep)
		while len(files) > keep:
			os.remove(files.pop(0))
		last_ckpt = time.time()
		last_checkpoint_step = step
		print(json.dumps({"event": "checkpoint", "step": step, "tokens": tokens_done, "path": path, "reason": reason, "checkpoint_bytes": os.path.getsize(path) if os.path.exists(path) else 0}, ensure_ascii=False), flush=True)

	model.train()
	while step < total_steps:
		if _time_budget_reached(session_deadline, margin_seconds):
			stop_reason = "time_budget"
			break
		lr = _warmup_cosine(step, args.warmup, total_steps, args.lr, args.end_lr)
		set_lr(lr)
		opt.zero_grad(set_to_none=True)
		loss_val = 0.0
		masked_val = 0
		n_micro = 0
		for micro in range(args.accum):
			batch = next_batch()
			inp, tgt, mask = _batch_tensors(batch, args.seq_len, dev)
			with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=args.amp_bf16):
				logits = model(inp, use_checkpoint=args.activation_checkpointing)
			loss, masked_tokens = _masked_loss(logits, tgt, mask, n_vocab)
			(loss / args.accum).backward()
			loss_val += float(loss.item())
			masked_val += masked_tokens
			n_micro += 1
			tokens_done += inp.numel()
			n_tok_window += inp.numel()
			n_masked_window += masked_tokens
		grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
		opt.step()
		step += 1
		checkpoint(reason="scheduled")
		if step % args.log_every == 0:
			dt = max(1e-6, time.time() - t_start)
			print(json.dumps({"event": "log", "step": step, "loss": loss_val / max(1, n_micro), "masked_tokens": masked_val, "lr": lr, "grad_norm": float(grad_norm), "tokens": tokens_done, "masked_tokens_total": tokens_done and n_masked_window, "tokens_per_sec": n_tok_window / dt, "masked_per_sec": n_masked_window / dt, "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3)}, ensure_ascii=False), flush=True)
			t_start = time.time()
			n_tok_window = 0
			n_masked_window = 0

	checkpoint(force=True, reason=stop_reason)
	holdout_metrics = {"eval_loss": None}
	if args.sft_holdout and os.path.exists(args.sft_holdout):
		holdout_blocks = list(iter_packed_sft(args.sft_holdout, tok, args.seq_len, args.micro_batch, n_vocab, epochs=1, pad_id=pad_id, eos_id=eos_id))
		holdout_batches = []
		b = []
		for si, ids, mask in holdout_blocks:
			b.append((ids[:args.seq_len], ids[1:args.seq_len + 1], mask[1:args.seq_len + 1]))
			if len(b) >= args.micro_batch:
				holdout_batches.append(b)
				b = []
		if b:
			holdout_batches.append(b)
		if holdout_batches:
			holdout_metrics = _evaluate(model, holdout_batches, n_vocab, args.eval_batches, dev, amp_dtype, args.amp_bf16, args.seq_len)
	print(json.dumps({"event": "sft_done", "step": step, "tokens": tokens_done, "tok_version": version[:12], "stop_reason": stop_reason, "steps_remaining": max(0, total_steps - step), **holdout_metrics}, ensure_ascii=False), flush=True)
	return {"step": step, "tokens": tokens_done, **holdout_metrics}


def _offline_dry_run(args):
	import tempfile
	from tokenizers import Tokenizer
	from kontur_tok import train_tokenizer_from_texts
	from build_sft import procedural_examples
	with tempfile.TemporaryDirectory() as tmp:
		tok_path = args.kontur_tok or os.path.join(tmp, "kontur-tok.json")
		if not os.path.exists(tok_path):
			samples = ["System User Assistant tool", VALID_SAMPLE, "int f(void) { return 0; }", "Телеграф" if False else "technical docs"]
			train_tokenizer_from_texts(iter(samples), tok_path, vocab_size=512)
		tok = Tokenizer.from_file(tok_path)
		sft_path = args.sft_data
		if not os.path.exists(sft_path):
			sft_path = os.path.join(tmp, "sft_train.jsonl")
			with open(sft_path, "w", encoding="utf-8") as f:
				for ex in procedural_examples(16, disjoint_prefix="dry"):
					f.write(json.dumps(ex, ensure_ascii=False) + "\n")
		n_vocab = tok.get_vocab_size()
		seq_len = min(int(args.seq_len or 4096), 256)
		blocks = list(iter_packed_sft(sft_path, tok, seq_len=seq_len, micro_batch=1, n_vocab=n_vocab, pad_id=tok.token_to_id("<|pad|>") or 0, eos_id=tok.token_to_id("<|eos|>")))
		if not blocks:
			raise RuntimeError("no packed SFT blocks")
		_, ids, mask = blocks[0]
		inp = torch.tensor([ids[:seq_len]], dtype=torch.long)
		tgt = torch.tensor([ids[1:seq_len + 1]], dtype=torch.long)
		masked = torch.tensor([mask[1:seq_len + 1]], dtype=torch.float32)
		logits = torch.zeros(1, seq_len, n_vocab)
		loss, n_masked = _masked_loss(logits, tgt, masked, n_vocab)
		if n_masked <= 0:
			raise RuntimeError("no assistant-masked targets in first block")
		masked_positions = int((masked == 0).sum().item())
		if masked_positions:
			poison = logits.clone()
			zero_idx = (masked == 0).nonzero()[0]
			b, pos = int(zero_idx[0].item()), int(zero_idx[1].item())
			poison[b, pos] = 1000.0
			loss_poison, _ = _masked_loss(poison, tgt, masked, n_vocab)
			if not torch.allclose(loss, loss_poison):
				raise RuntimeError("loss mask check failed")
		print(json.dumps({"event": "sft_dry_run", "dry_run": True, "n_vocab": n_vocab, "n_blocks": len(blocks), "seq_len": seq_len, "n_masked_targets_first_block": n_masked, "n_unmasked_targets_first_block": masked_positions, "mask_checked": True, "rendered": True, "packing": seq_len, "sft_data": sft_path}, ensure_ascii=False), flush=True)
		return {"dry_run": True, "n_blocks": len(blocks), "n_masked": n_masked}

VALID_SAMPLE = "<|think|>x<|/think|><|grep|>x<|/grep|><|peek|>a<|/peek|><|patch|>a\n@@ x\n- a\n+ b\n<|/patch|><|build|>make<|/build|>"

def _load_config(path):
	import yaml
	with open(path, encoding="utf-8") as f:
		return yaml.safe_load(f) or {}

def main():
	pre = argparse.ArgumentParser(add_help=False)
	pre.add_argument("--config", default=None)
	pre_args, _ = pre.parse_known_args()
	ap = argparse.ArgumentParser(prog="kontur-train-sft")
	ap.add_argument("--config", default=None)
	ap.add_argument("--dry-run", action="store_true")
	ap.add_argument("--kontur-tok", default=None)
	ap.add_argument("--shards", default=None)
	ap.add_argument("--sft-data", default="/content/drive/MyDrive/kontur/sft/sft_train.jsonl")
	ap.add_argument("--sft-holdout", default="/content/drive/MyDrive/kontur/sft/sft_holdout.jsonl")
	ap.add_argument("--out", default="/content/drive/MyDrive/kontur/sft_ckpt")
	ap.add_argument("--resume-from", default=None)
	ap.add_argument("--d-model", type=int, default=768)
	ap.add_argument("--n-layers", type=int, default=32)
	ap.add_argument("--n-heads", type=int, default=6)
	ap.add_argument("--d-head", type=int, default=128)
	ap.add_argument("--d-ff", type=int, default=1664)
	ap.add_argument("--mup-base-width", type=int, default=768)
	ap.add_argument("--mup-base-d-ff", type=int, default=1664)
	ap.add_argument("--bitlinear", action="store_true", default=True)
	ap.add_argument("--no-bitlinear", dest="bitlinear", action="store_false")
	ap.add_argument("--allow-neg-eigval", action="store_true", default=True)
	ap.add_argument("--seq-len", type=int, default=4096)
	ap.add_argument("--micro-batch", type=int, default=1)
	ap.add_argument("--accum", type=int, default=8)
	ap.add_argument("--epochs", type=int, default=3)
	ap.add_argument("--tokens-total", type=float, default=1_000_000)
	ap.add_argument("--lr", type=float, default=3e-4)
	ap.add_argument("--end-lr", type=float, default=0.0)
	ap.add_argument("--warmup", type=int, default=50)
	ap.add_argument("--b1", type=float, default=0.9)
	ap.add_argument("--b2", type=float, default=0.95)
	ap.add_argument("--weight-decay", type=float, default=0.0)
	ap.add_argument("--use-wd", action="store_true")
	ap.add_argument("--grad-clip", type=float, default=1.0)
	ap.add_argument("--amp-bf16", action="store_true", default=True)
	ap.add_argument("--no-amp", dest="amp_bf16", action="store_false")
	ap.add_argument("--activation-checkpointing", action="store_true", default=True)
	ap.add_argument("--no-checkpointing", dest="activation_checkpointing", action="store_false")
	ap.add_argument("--ckpt-every-minutes", type=float, default=10.0)
	ap.add_argument("--keep", type=int, default=2)
	ap.add_argument("--auto-resume", action="store_true", default=True)
	ap.add_argument("--no-auto-resume", dest="auto_resume", action="store_false")
	ap.add_argument("--max-hours", type=float, default=None)
	ap.add_argument("--stop-at", default=None)
	ap.add_argument("--stop-margin-minutes", type=float, default=20.0)
	ap.add_argument("--log-every", type=int, default=10)
	ap.add_argument("--eval-batches", type=int, default=32)
	ap.add_argument("--seed", type=int, default=0)
	if pre_args.config:
		cfg = _load_config(pre_args.config)
		known = {a.dest for a in ap._actions}
		defaults = {k.replace("-", "_"): v for k, v in cfg.items() if k.replace("-", "_") in known}
		ap.set_defaults(**defaults)
	args = ap.parse_args()
	if args.dry_run:
		_offline_dry_run(args)
		return
	if not args.kontur_tok:
		raise SystemExit("--kontur-tok is required (or config kontur_tok)")
	train(args)

if __name__ == "__main__":
	main()
