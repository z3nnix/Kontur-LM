import argparse
import glob
import json
import os
import time

import fla
import numpy as np
import torch
import torch.nn.functional as F
from fla.models.utils import Cache
from tokenizers import Tokenizer

from bitlinear import apply_bitlinear
from checkpoint import assert_tok_version_match, load_shard_manifest
from kontur_core import KonturCore
from kontur_tok import tok_version
from mup import apply_muP_init, muP_param_groups
from train_phase2 import iterate_shards


def synthetic_iter(seq_len, micro_batch, n_vocab, seed, length):
	gen = torch.Generator().manual_seed(seed)
	pool = torch.randint(1, n_vocab, (length,), generator=gen, dtype=torch.long).numpy()

	def make():
		pos = 0
		block = seq_len * micro_batch
		while True:
			if pos + block + 1 > pool.size:
				pos = 0
			win = pool[pos:pos + block + 1]
			inp = win[:block].reshape(micro_batch, seq_len)
			tgt = win[1:block + 1].reshape(micro_batch, seq_len)
			pos += block
			yield 0, pos, inp, tgt

	return make


def load_ids(args, n_vocab, max_len):
	if args.shards:
		shards = sorted(glob.glob(os.path.join(args.shards, "shard_*.bin")))
		arr = np.memmap(shards[0], dtype=np.uint16, mode="r")
		try:
			n = min(max_len, int(arr.size))
			ids = torch.from_numpy(np.array(arr[:n], dtype=np.int64))
		finally:
			arr._mmap.close()
		return ids
	gen = torch.Generator().manual_seed(args.seed + 1)
	return torch.randint(1, n_vocab, (max_len,), generator=gen, dtype=torch.long)


def state_norm(model, ids, lens, dev):
	out = {}
	model.eval()
	for length in lens:
		if ids.numel() < length:
			reps = (length + ids.numel() - 1) // ids.numel()
			x = ids.repeat(reps)[:length]
		else:
			x = ids[:length]
		x = x.view(1, -1).to(dev)
		try:
			with torch.no_grad():
				h = model.emb(x)
				for block in model.blocks:
					h = block(h)
				mixer = model.blocks[-1].mixer
				_, _, past = mixer(model.blocks[-1].norm1(h), use_cache=True, past_key_values=Cache())
				state = past[mixer.layer_idx]["recurrent_state"]
				out[str(length)] = float(torch.linalg.vector_norm(state.float()).item())
		except torch.cuda.OutOfMemoryError:
			torch.cuda.empty_cache()
			out[str(length)] = None
	model.train()
	return out


def train_run(args, shape, base_width, base_d_ff, bitlinear, make_iter, n_vocab, ids, dev):
	torch.manual_seed(args.seed)
	model = KonturCore(
		n_vocab=n_vocab,
		d_model=shape["d_model"],
		n_layers=shape["n_layers"],
		n_heads=shape["n_heads"],
		d_head=shape["d_head"],
		d_ff=shape["d_ff"],
		allow_neg_eigval=shape["allow_neg_eigval"],
	)
	if bitlinear:
		apply_bitlinear(model)
	apply_muP_init(model, base_width=base_width, base_d_ff=base_d_ff)
	model = model.to(dev)
	groups = muP_param_groups(model, args.lr, 0.0, base_width=base_width, base_d_ff=base_d_ff)
	opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), weight_decay=0.0, foreach=False)

	def set_lr(step):
		lr = args.lr * min(1.0, (step + 1) / max(1, args.warmup))
		for group in opt.param_groups:
			group["lr"] = lr * group.get("scale", 1.0)

	it = make_iter()
	wraps = 0
	losses = []
	grad_last = 0.0
	t0 = time.time()
	torch.cuda.synchronize()
	torch.cuda.reset_peak_memory_stats()
	model.train()
	for step in range(args.steps):
		set_lr(step)
		opt.zero_grad(set_to_none=True)
		loss_val = 0.0
		for _ in range(args.accum):
			try:
				_, _, inp_np, tgt_np = next(it)
			except StopIteration:
				wraps += 1
				it = make_iter()
				_, _, inp_np, tgt_np = next(it)
			inp = torch.tensor(inp_np, device=dev)
			tgt = torch.tensor(tgt_np, device=dev)
			with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
				logits = model(inp, use_checkpoint=args.activation_checkpointing)
				loss = F.cross_entropy(logits.float().reshape(-1, n_vocab), tgt.reshape(-1))
			(loss / args.accum).backward()
			loss_val += float(loss.detach())
		grad_last = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
		opt.step()
		losses.append(loss_val / args.accum)
	torch.cuda.synchronize()
	dt = time.time() - t0
	tokens = args.steps * args.seq_len * args.micro_batch * args.accum
	peak = torch.cuda.max_memory_allocated() / 1e9
	norms = state_norm(model, ids, args.state_norm_lens, dev)
	tail = losses[-min(10, len(losses)):]
	return {
		"bitlinear": bitlinear,
		"nparams": sum(p.numel() for p in model.parameters()),
		"steps": args.steps,
		"tokens": tokens,
		"seconds": dt,
		"tokens_per_sec": tokens / max(1e-9, dt),
		"step_sec": dt / max(1, args.steps),
		"loss_first": losses[0],
		"loss_last": losses[-1],
		"loss_avg_last10": sum(tail) / len(tail),
		"losses": losses,
		"grad_norm_last": grad_last,
		"peak_mem_gb": peak,
		"data_wraps": wraps,
		"S_norm": norms,
	}


def main():
	ap = argparse.ArgumentParser(prog="smoke-phase1")
	ap.add_argument("--shards", default=None)
	ap.add_argument("--kontur-tok", default=None)
	ap.add_argument("--seq-len", type=int, default=1024)
	ap.add_argument("--micro-batch", type=int, default=1)
	ap.add_argument("--accum", type=int, default=1)
	ap.add_argument("--steps", type=int, default=100)
	ap.add_argument("--warmup", type=int, default=10)
	ap.add_argument("--lr", type=float, default=3e-3)
	ap.add_argument("--d-model", type=int, default=256)
	ap.add_argument("--n-layers", type=int, default=8)
	ap.add_argument("--n-heads", type=int, default=4)
	ap.add_argument("--d-head", type=int, default=64)
	ap.add_argument("--d-ff", type=int, default=512)
	ap.add_argument("--allow-neg-eigval", action=argparse.BooleanOptionalAction, default=False)
	ap.add_argument("--bitlinear", action=argparse.BooleanOptionalAction, default=True)
	ap.add_argument("--activation-checkpointing", action=argparse.BooleanOptionalAction, default=True)
	ap.add_argument("--compare", action="store_true")
	ap.add_argument("--mup-widths", default="")
	ap.add_argument("--mup-base-width", type=int, default=None)
	ap.add_argument("--mup-base-d-ff", type=int, default=None)
	ap.add_argument("--mup-d-head", type=int, default=64)
	ap.add_argument("--mup-d-ff-mult", type=int, default=2)
	ap.add_argument("--state-norm-lens", default="4096,16384")
	ap.add_argument("--out-json", default=None)
	ap.add_argument("--seed", type=int, default=0)
	args = ap.parse_args()

	dev = "cuda" if torch.cuda.is_available() else "cpu"
	if dev != "cuda":
		raise RuntimeError("Kontur-Core GatedDeltaNet2 requires CUDA")
	args.state_norm_lens = [int(x) for x in args.state_norm_lens.split(",") if x]

	version = None
	total_tokens = None
	if args.shards:
		if not args.kontur_tok:
			raise ValueError("--kontur-tok is required with --shards")
		tok = Tokenizer.from_file(args.kontur_tok)
		n_vocab = tok.get_vocab_size()
		manifest = load_shard_manifest(args.shards)
		version = tok_version(tok)
		assert_tok_version_match(version, shard_manifest=manifest, tokenizer_tok_version=version)
		if manifest.get("n_vocab") != n_vocab:
			raise ValueError("n_vocab mismatch: shard %s vs tokenizer %s" % (manifest.get("n_vocab"), n_vocab))
		total_tokens = manifest.get("total_tokens")
		make_iter = lambda: iterate_shards(args.shards, args.seq_len, args.micro_batch, n_vocab)
		data_info = {
			"kind": "shards",
			"shards": os.path.abspath(args.shards),
			"kontur_tok": os.path.abspath(args.kontur_tok),
			"tok_version": version,
			"n_vocab": n_vocab,
			"total_tokens": total_tokens,
		}
	else:
		n_vocab = 32768
		length = max(args.seq_len * args.micro_batch * 8, max(args.state_norm_lens), 1 << 15)
		make_iter = synthetic_iter(args.seq_len, args.micro_batch, n_vocab, args.seed, length)
		data_info = {"kind": "synthetic", "n_vocab": n_vocab, "seed": args.seed, "pool": length}

	shape = {
		"d_model": args.d_model,
		"n_layers": args.n_layers,
		"n_heads": args.n_heads,
		"d_head": args.d_head,
		"d_ff": args.d_ff,
		"allow_neg_eigval": args.allow_neg_eigval,
	}
	base_width = args.mup_base_width or shape["d_model"]
	base_d_ff = args.mup_base_d_ff or shape["d_ff"]
	ids = load_ids(args, n_vocab, max(args.state_norm_lens + [args.seq_len * args.micro_batch]))

	runs = {}
	if args.compare:
		runs["bf16"] = train_run(args, shape, base_width, base_d_ff, False, make_iter, n_vocab, ids, dev)
		runs["ste"] = train_run(args, shape, base_width, base_d_ff, True, make_iter, n_vocab, ids, dev)
	else:
		name = "ste" if args.bitlinear else "bf16"
		runs[name] = train_run(args, shape, base_width, base_d_ff, args.bitlinear, make_iter, n_vocab, ids, dev)

	mup = None
	if args.mup_widths:
		widths = [int(x) for x in args.mup_widths.split(",") if x]
		mup = {}
		for width in widths:
			heads = max(1, width // args.mup_d_head)
			if heads * args.mup_d_head != width:
				raise ValueError("width %d is not a multiple of d_head %d" % (width, args.mup_d_head))
			sub = dict(shape, d_model=width, n_heads=heads, d_head=args.mup_d_head, d_ff=args.mup_d_ff_mult * width)
			sub_base_width = args.mup_base_width or min(widths)
			sub_base_ff = args.mup_base_d_ff or args.mup_d_ff_mult * sub_base_width
			mup[str(width)] = train_run(args, sub, sub_base_width, sub_base_ff, False, make_iter, n_vocab, ids, dev)

	report = {
		"device": dev,
		"gpu": torch.cuda.get_device_name(0),
		"torch": torch.__version__,
		"cuda": torch.version.cuda,
		"fla": fla.__version__,
		"config": {
			"seq_len": args.seq_len,
			"micro_batch": args.micro_batch,
			"accum": args.accum,
			"steps": args.steps,
			"warmup": args.warmup,
			"lr": args.lr,
			"activation_checkpointing": args.activation_checkpointing,
			"shape": shape,
			"mup_base_width": base_width,
			"mup_base_d_ff": base_d_ff,
			"seed": args.seed,
		},
		"data": data_info,
		"runs": runs,
		"mup": mup,
	}
	if "bf16" in runs and "ste" in runs:
		report["loss_gap_last10"] = runs["ste"]["loss_avg_last10"] - runs["bf16"]["loss_avg_last10"]
	text = json.dumps(report, ensure_ascii=False, indent=2)
	print(text, flush=True)
	if args.out_json:
		os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
		with open(args.out_json, "w", encoding="utf-8") as f:
			f.write(text)


if __name__ == "__main__":
	main()
