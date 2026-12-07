import argparse
import json
import os
import time

import fla
import torch
import torch.nn.functional as F
import yaml

from bitlinear import apply_bitlinear
from checkpoint import save_checkpoint
from kontur_core import KonturCore
from mup import apply_muP_init, muP_param_groups
from train_phase2 import _state_norm


def load_config(path):
	if not path:
		return {}
	with open(path, "r", encoding="utf-8") as f:
		return yaml.safe_load(f) or {}


def pick(value, cfg, key, default):
	if value is not None:
		return value
	return cfg.get(key, default)


def build_model(args, cfg):
	d_model = int(pick(args.d_model, cfg, "d_model", 768))
	n_layers = int(pick(args.n_layers, cfg, "n_layers", 32))
	n_heads = int(pick(args.n_heads, cfg, "n_heads", 6))
	d_head = int(pick(args.d_head, cfg, "d_head", 128))
	d_ff = int(pick(args.d_ff, cfg, "d_ff", 1664))
	allow_neg = bool(pick(args.allow_neg_eigval, cfg, "allow_neg_eigval", False))
	bitlinear = bool(pick(args.bitlinear, cfg, "bitlinear", True))
	model = KonturCore(
		n_vocab=args.n_vocab,
		d_model=d_model,
		n_layers=n_layers,
		n_heads=n_heads,
		d_head=d_head,
		d_ff=d_ff,
		allow_neg_eigval=allow_neg,
	)
	if bitlinear:
		apply_bitlinear(model)
	apply_muP_init(
		model,
		base_width=int(cfg.get("mup_base_width", d_model)),
		base_d_ff=int(cfg.get("mup_base_d_ff", d_ff)),
	)
	return model, {
		"d_model": d_model,
		"n_layers": n_layers,
		"n_heads": n_heads,
		"d_head": d_head,
		"d_ff": d_ff,
		"allow_neg_eigval": allow_neg,
		"bitlinear": bitlinear,
	}


def main():
	ap = argparse.ArgumentParser(prog="kontur-bench")
	ap.add_argument("--config", default="configs/kontur-0.3b.yaml")
	ap.add_argument("--n-vocab", type=int, default=32768)
	ap.add_argument("--seq-len", type=int, default=None)
	ap.add_argument("--micro-batch", type=int, default=None)
	ap.add_argument("--accum", type=int, default=None)
	ap.add_argument("--steps", type=int, default=12)
	ap.add_argument("--warmup", type=int, default=3)
	ap.add_argument("--lr", type=float, default=1e-4)
	ap.add_argument("--weight-decay", type=float, default=0.0)
	ap.add_argument("--d-model", type=int, default=None)
	ap.add_argument("--n-layers", type=int, default=None)
	ap.add_argument("--n-heads", type=int, default=None)
	ap.add_argument("--d-head", type=int, default=None)
	ap.add_argument("--d-ff", type=int, default=None)
	ap.add_argument("--allow-neg-eigval", action=argparse.BooleanOptionalAction, default=None)
	ap.add_argument("--bitlinear", action=argparse.BooleanOptionalAction, default=None)
	ap.add_argument("--activation-checkpointing", action=argparse.BooleanOptionalAction, default=None)
	ap.add_argument("--checkpoint", default=None)
	ap.add_argument("--keep-checkpoint", action="store_true")
	ap.add_argument("--out-json", default=None)
	ap.add_argument("--seed", type=int, default=0)
	args = ap.parse_args()

	if not torch.cuda.is_available():
		raise RuntimeError("Kontur-Core GatedDeltaNet2 requires CUDA")
	dev = "cuda"
	torch.manual_seed(args.seed)

	cfg = load_config(args.config)
	model, shape = build_model(args, cfg)
	model = model.to(dev)
	seq_len = int(pick(args.seq_len, cfg, "seq_len", 4096))
	micro_batch = int(pick(args.micro_batch, cfg, "micro_batch", 1))
	accum = int(pick(args.accum, cfg, "accum", 1))
	activation_checkpointing = bool(pick(args.activation_checkpointing, cfg, "activation_checkpointing", True))

	param_groups = muP_param_groups(
		model,
		args.lr,
		args.weight_decay,
		base_width=int(cfg.get("mup_base_width", shape["d_model"])),
		base_d_ff=int(cfg.get("mup_base_d_ff", shape["d_ff"])),
	)
	opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), weight_decay=0.0, foreach=False)

	gen = torch.Generator(device="cpu").manual_seed(args.seed)
	batch = torch.randint(0, args.n_vocab, (micro_batch, seq_len + 1), generator=gen, dtype=torch.long).to(dev)
	inp = batch[:, :-1]
	tgt = batch[:, 1:]

	warmup = max(0, min(args.warmup, args.steps - 1))
	model.train()
	torch.cuda.synchronize()
	t0 = time.time()
	loss_val = 0.0
	for step in range(args.steps):
		opt.zero_grad(set_to_none=True)
		loss_val = 0.0
		for _ in range(accum):
			with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
				logits = model(inp, use_checkpoint=activation_checkpointing)
				loss = F.cross_entropy(logits.float().reshape(-1, args.n_vocab), tgt.reshape(-1))
			(loss / accum).backward()
			loss_val += float(loss.detach())
		torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
		opt.step()
		if warmup > 0 and step + 1 == warmup:
			torch.cuda.synchronize()
			t0 = time.time()
			torch.cuda.reset_peak_memory_stats()
	torch.cuda.synchronize()
	dt = time.time() - t0
	measured_steps = max(1, args.steps - warmup)
	tokens = measured_steps * seq_len * micro_batch * accum
	peak_alloc = torch.cuda.max_memory_allocated() / 1e9
	peak_reserved = torch.cuda.max_memory_reserved() / 1e9
	nparams = sum(p.numel() for p in model.parameters())
	s_norm = _state_norm(model)

	ckpt = None
	if args.checkpoint:
		torch.cuda.synchronize()
		c0 = time.time()
		save_checkpoint(
			args.checkpoint,
			model,
			opt,
			step=args.steps,
			tokens=tokens,
			tok_version="bench",
			config=dict(shape, seq_len=seq_len, micro_batch=micro_batch, accum=accum),
			mup="muP-width-v2",
		)
		torch.cuda.synchronize()
		ckpt = {
			"path": os.path.abspath(args.checkpoint),
			"seconds": time.time() - c0,
			"gb": os.path.getsize(args.checkpoint) / 1e9,
		}
		if not args.keep_checkpoint:
			os.remove(args.checkpoint)

	report = {
		"device": dev,
		"gpu": torch.cuda.get_device_name(0),
		"torch": torch.__version__,
		"cuda": torch.version.cuda,
		"fla": fla.__version__,
		"nparams": nparams,
		"shape": shape,
		"seq_len": seq_len,
		"micro_batch": micro_batch,
		"accum": accum,
		"tokens_per_step": seq_len * micro_batch * accum,
		"steps": args.steps,
		"warmup": warmup,
		"measured_steps": measured_steps,
		"tokens": tokens,
		"seconds": dt,
		"step_sec": dt / measured_steps,
		"tokens_per_sec": tokens / max(1e-9, dt),
		"peak_mem_gb": peak_alloc,
		"peak_reserved_gb": peak_reserved,
		"loss_last": loss_val / max(1, accum),
		"activation_checkpointing": activation_checkpointing,
		"S_norm": s_norm,
		"checkpoint": ckpt,
	}
	text = json.dumps(report, ensure_ascii=False, indent=2)
	print(text, flush=True)
	if args.out_json:
		os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
		with open(args.out_json, "w", encoding="utf-8") as f:
			f.write(text)


if __name__ == "__main__":
	main()
