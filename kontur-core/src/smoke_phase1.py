import argparse
import time

import torch

from fla.models.utils import Cache

from kontur_core import KonturCore
from bitlinear import apply_bitlinear
from mup import apply_muP_init, muP_param_groups

def make_data(n_vocab, seq_len, reps, dev):
	g = torch.Generator().manual_seed(0)
	pattern = torch.randint(0, n_vocab, (seq_len,), generator=g)
	return pattern.repeat(reps).unsqueeze(0).to(dev)

def state_norm(mixer, x):
	mixer.eval()
	with torch.no_grad():
		_, _, past = mixer(x, use_cache=True, past_key_values=Cache())
	layer = past[mixer.layer_idx]
	s = layer["recurrent_state"]
	return float(torch.linalg.vector_norm(s.float()).item()), tuple(s.shape)

def run(use_bitlinear, steps, n_vocab, d_model, n_layers, n_heads, d_head, d_ff, seq_len, accum, dev, lr, amp, use_checkpoint):
	torch.manual_seed(0)
	model = KonturCore(n_vocab=n_vocab, d_model=d_model, n_layers=n_layers, n_heads=n_heads, d_head=d_head, d_ff=d_ff).to(dev)
	if use_bitlinear:
		apply_bitlinear(model)
	apply_muP_init(model)
	model = model.to(dev)
	opt = torch.optim.AdamW(muP_param_groups(model, lr), betas=(0.9, 0.95), weight_decay=0.0)
	data = make_data(n_vocab, seq_len, 8, dev)
	inp = data[:, :-1]
	tgt = data[:, 1:].long()
	tokens_per_micro = inp.numel()
	amp_dtype = torch.bfloat16 if amp else torch.float32

	def forward_loss():
		with torch.autocast(device_type=dev, dtype=amp_dtype, enabled=amp):
			logits = model(inp, use_checkpoint=use_checkpoint)
			return torch.nn.functional.cross_entropy(logits.float().reshape(-1, n_vocab), tgt.reshape(-1))

	first = None
	if dev == "cuda":
		torch.cuda.synchronize()
	t0 = time.time()
	n_tokens = 0
	for step in range(steps):
		opt.zero_grad(set_to_none=True)
		for micro in range(accum):
			loss = forward_loss()
			(loss / accum).backward()
			n_tokens += tokens_per_micro
		torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
		opt.step()
		if first is None:
			first = loss.item()
	last = loss.item()
	if dev == "cuda":
		torch.cuda.synchronize()
	dt = time.time() - t0
	tok_per_s = n_tokens / dt if dt > 0 else 0.0

	model.eval()
	mixer = model.blocks[-1].mixer
	with torch.no_grad():
		h = model.emb(inp)
		for b in model.blocks:
			h = b(h)
	norm_val, shape = state_norm(mixer, model.blocks[-1].norm1(h))

	return {"first": first, "last": last, "tok_per_s": tok_per_s, "S_norm": norm_val, "S_shape": shape, "steps": steps, "accum": accum, "n_tokens": n_tokens, "bitlinear": use_bitlinear, "amp_bf16": amp, "activation_checkpoint": use_checkpoint, "fp32_master": True}

def main():
	ap = argparse.ArgumentParser(prog="smoke-phase1")
	ap.add_argument("--steps", type=int, default=50)
	ap.add_argument("--n-vocab", type=int, default=128)
	ap.add_argument("--d-model", type=int, default=64)
	ap.add_argument("--n-layers", type=int, default=2)
	ap.add_argument("--n-heads", type=int, default=2)
	ap.add_argument("--d-head", type=int, default=32)
	ap.add_argument("--d-ff", type=int, default=128)
	ap.add_argument("--seq-len", type=int, default=32)
	ap.add_argument("--accum", type=int, default=1)
	ap.add_argument("--lr", type=float, default=3e-3)
	ap.add_argument("--amp", action="store_true", default=True)
	ap.add_argument("--no-amp", dest="amp", action="store_false")
	ap.add_argument("--no-checkpoint", action="store_true")
	ap.add_argument("--compare", action="store_true")
	args = ap.parse_args()

	dev = "cuda" if torch.cuda.is_available() else "cpu"
	kw = dict(steps=args.steps, n_vocab=args.n_vocab, d_model=args.d_model, n_layers=args.n_layers, n_heads=args.n_heads, d_head=args.d_head, d_ff=args.d_ff, seq_len=args.seq_len, accum=args.accum, dev=dev, lr=args.lr, amp=args.amp, use_checkpoint=not args.no_checkpoint)

	if args.compare:
		base = run(use_bitlinear=False, **kw)
		tern = run(use_bitlinear=True, **kw)
		print("bf16-baseline :", base)
		print("bitlinear-ste :", tern)
	else:
		print(run(use_bitlinear=True, **kw))

if __name__ == "__main__":
	main()
