import argparse
import json
import os
import time

import torch
from tokenizers import Tokenizer

from bitlinear import apply_bitlinear
from checkpoint import load_checkpoint, load_shard_manifest
from kontur_core import KonturCore
from kontur_tok import tok_version
from mup import apply_muP_init
from train_phase2 import _state_norm, iterate_shards

def _model_args(ckpt, config_path):
	if config_path:
		import yaml
		with open(config_path, "r", encoding="utf-8") as f:
			return yaml.safe_load(f) or {}
	state = torch.load(ckpt, map_location="cpu", weights_only=False)
	cfg = state.get("config") or {}
	if not cfg:
		raise ValueError("checkpoint has no config; pass --config")
	return cfg

def _key(cfg, name, default=None):
	if name in cfg:
		return cfg[name]
	return cfg.get(name.replace("_", "-"), default)

def build_from_config(cfg, n_vocab):
	model = KonturCore(
		n_vocab=n_vocab,
		d_model=int(_key(cfg, "d_model", 768)),
		n_layers=int(_key(cfg, "n_layers", 32)),
		n_heads=int(_key(cfg, "n_heads", 6)),
		d_head=int(_key(cfg, "d_head", 128)),
		d_ff=int(_key(cfg, "d_ff", 1664)),
		allow_neg_eigval=bool(_key(cfg, "allow_neg_eigval", False)),
	)
	if bool(_key(cfg, "bitlinear", True)):
		apply_bitlinear(model)
	apply_muP_init(model, base_width=int(_key(cfg, "mup_base_width", model.emb.embedding_dim)), base_d_ff=int(_key(cfg, "mup_base_d_ff", model.blocks[0].ffn.gate.out_features)))
	return model

@torch.no_grad()
def eval_ce(model, model_args, shards, n_vocab, seq_len, micro_batch, max_batches, dev, amp_bf16):
	model.eval()
	it = iterate_shards(shards, seq_len, micro_batch, n_vocab)
	total_loss = 0.0
	total_tokens = 0
	n_batches = 0
	t0 = time.time()
	amp_dtype = torch.bfloat16 if amp_bf16 else torch.float32
	for si, pos, inp_np, tgt_np in it:
		inp = torch.tensor(inp_np, device=dev)
		tgt = torch.tensor(tgt_np, device=dev)
		with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=amp_bf16):
			logits = model(inp)
			loss = torch.nn.functional.cross_entropy(logits.float().reshape(-1, n_vocab), tgt.reshape(-1), reduction="sum")
		total_loss += float(loss)
		total_tokens += int(tgt.numel())
		n_batches += 1
		if max_batches > 0 and n_batches >= max_batches:
			break
	dt = max(1e-6, time.time() - t0)
	mean = total_loss / max(1, total_tokens)
	return {
		"batches": n_batches,
		"tokens": total_tokens,
		"loss": mean,
		"perplexity": float(torch.exp(torch.tensor(mean))),
		"tokens_per_sec": total_tokens / dt,
		"seconds": dt,
	}

@torch.no_grad()
def generate(model, tok, prompt, n_tokens, dev, temperature=0.0):
	model.eval()
	ids = tok.encode(prompt, add_special_tokens=False).ids if prompt else []
	eos = tok.token_to_id("<|eos|>")
	if not ids:
		bos = tok.token_to_id("<|bos|>")
		ids = [bos if bos is not None else 0]
	out = list(ids)
	for _ in range(int(n_tokens)):
		x = torch.tensor([out[-1024:]], device=dev, dtype=torch.long)
		logits = model(x)
		next_logits = logits[0, -1].float()
		if temperature and temperature > 0:
			probs = torch.softmax(next_logits / temperature, dim=-1)
			nxt = int(torch.multinomial(probs, 1))
		else:
			nxt = int(torch.argmax(next_logits))
		out.append(nxt)
		if eos is not None and nxt == eos:
			break
	return tok.decode(out, skip_special_tokens=False)

def main():
	ap = argparse.ArgumentParser(prog="kontur-eval")
	ap.add_argument("--ckpt", default=None)
	ap.add_argument("--out", default="/content/drive/MyDrive/kontur/ckpt")
	ap.add_argument("--config", default=None)
	ap.add_argument("--kontur-tok", required=True)
	ap.add_argument("--shards", required=True)
	ap.add_argument("--holdout", default=None)
	ap.add_argument("--seq-len", type=int, default=4096)
	ap.add_argument("--micro-batch", type=int, default=1)
	ap.add_argument("--max-batches", type=int, default=32)
	ap.add_argument("--gen-tokens", type=int, default=64)
	ap.add_argument("--prompt", default="int main(void) {\n")
	ap.add_argument("--temperature", type=float, default=0.0)
	ap.add_argument("--out-json", default=None)
	ap.add_argument("--no-amp", dest="amp_bf16", action="store_false")
	args = ap.parse_args()

	dev = "cuda" if torch.cuda.is_available() else "cpu"
	if dev != "cuda":
		raise RuntimeError("Kontur-Core GatedDeltaNet2 requires CUDA")
	ckpt = args.ckpt or os.path.join(args.out, "latest.pt")
	cfg = _model_args(ckpt, args.config)
	tok = Tokenizer.from_file(args.kontur_tok)
	n_vocab = tok.get_vocab_size()
	version = tok_version(tok)
	manifest = load_shard_manifest(args.shards)
	if manifest.get("n_vocab") != n_vocab:
		raise ValueError("n_vocab mismatch: shard %s vs tokenizer %s" % (manifest.get("n_vocab"), n_vocab))
	model = build_from_config(cfg, n_vocab).to(dev)
	meta = load_checkpoint(ckpt, model, map_location=dev, require_tok_version=True, tokenizer_tok_version=version, shard_manifest=manifest)
	holdout = args.holdout
	if holdout is None:
		cand = os.path.join(os.path.dirname(os.path.abspath(args.shards.rstrip("/"))), "holdout")
		holdout = cand if os.path.exists(os.path.join(cand, "manifest.json")) else args.shards
	ce = eval_ce(model, cfg, holdout, n_vocab, args.seq_len, args.micro_batch, args.max_batches, dev, args.amp_bf16)
	sample = generate(model, tok, args.prompt, args.gen_tokens, dev, args.temperature)
	report = {
		"checkpoint": os.path.abspath(ckpt),
		"step": meta.get("step"),
		"tokens": meta.get("tokens"),
		"holdout": os.path.abspath(holdout),
		"ce": ce,
		"state_norm": _state_norm(model),
		"sample": sample,
	}
	text = json.dumps(report, ensure_ascii=False, indent=2)
	print(text, flush=True)
	if args.out_json:
		os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
		with open(args.out_json, "w", encoding="utf-8") as f:
			f.write(text)

if __name__ == "__main__":
	main()
