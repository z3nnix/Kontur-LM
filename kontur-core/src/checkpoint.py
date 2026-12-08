import glob
import json
import os

import torch

def _step_of(path):
	base = os.path.basename(path)
	if not base.startswith("ckpt_") or not base.endswith(".pt"):
		return -1
	try:
		return int(base[len("ckpt_"):-len(".pt")])
	except ValueError:
		return -1

def list_checkpoints(out_dir):
	paths = [p for p in glob.glob(os.path.join(out_dir, "ckpt_*.pt")) if _step_of(p) >= 0]
	paths.sort(key=_step_of)
	return paths

def load_shard_manifest(shard_dir):
	with open(os.path.join(shard_dir, "manifest.json"), "r", encoding="utf-8") as f:
		return json.load(f)

def assert_tok_version_match(saved_tok_version, shard_manifest=None, tokenizer_tok_version=None, shard_tok_version=None):
	if shard_manifest is not None and shard_tok_version is None:
		shard_tok_version = shard_manifest.get("tok_version")
	versions = [v for v in (saved_tok_version, tokenizer_tok_version, shard_tok_version) if v is not None]
	if not versions:
		raise ValueError("no tok_version to verify; refusing to resume")
	first = versions[0]
	for v in versions[1:]:
		if v != first:
			raise ValueError("tok_version mismatch: checkpoint=%r tokenizer=%r shard=%r" % (saved_tok_version, tokenizer_tok_version, shard_tok_version))
	return first

def save_checkpoint(path, model, optimizer=None, step=0, scheduler=None, shard_index=0, shard_offset=0, tokens=0, tok_version=None, config=None, mup=None):
	state = {
		"checkpoint_version": 1,
		"model": model.state_dict(),
		"step": step,
		"shard_index": shard_index,
		"shard_offset": shard_offset,
		"tokens": tokens,
		"tok_version": tok_version,
		"config": config,
		"mup": mup,
		"rng_torch": torch.get_rng_state(),
		"rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
	}
	if optimizer is not None:
		state["optimizer"] = optimizer.state_dict()
	if scheduler is not None:
		state["scheduler"] = scheduler.state_dict()
	os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
	tmp = path + ".tmp"
	torch.save(state, tmp)
	fd = os.open(tmp, os.O_RDWR)
	try:
		os.fsync(fd)
	finally:
		os.close(fd)
	os.replace(tmp, path)
	if os.path.getsize(path) <= 0:
		raise RuntimeError("checkpoint write produced empty file: %s" % path)
	return path

def load_checkpoint(path, model, optimizer=None, scheduler=None, map_location="cpu", restore_rng=True, require_tok_version=False, tokenizer_tok_version=None, shard_manifest=None, shard_dir=None):
	state = torch.load(path, map_location="cpu", weights_only=False)
	if shard_manifest is None and shard_dir is not None:
		shard_manifest = load_shard_manifest(shard_dir)
	if require_tok_version or tokenizer_tok_version is not None or shard_manifest is not None:
		assert_tok_version_match(state.get("tok_version"), shard_manifest=shard_manifest, tokenizer_tok_version=tokenizer_tok_version)
	model.load_state_dict(state["model"])
	if optimizer is not None and "optimizer" in state:
		optimizer.load_state_dict(state["optimizer"])
	if scheduler is not None and "scheduler" in state:
		scheduler.load_state_dict(state["scheduler"])
	if restore_rng:
		torch.set_rng_state(state["rng_torch"].cpu().to(torch.uint8))
		if state.get("rng_cuda") is not None and torch.cuda.is_available():
			torch.cuda.set_rng_state_all([s.cpu().to(torch.uint8) for s in state["rng_cuda"]])
	meta = {k: state.get(k) for k in ("step", "shard_index", "shard_offset", "tokens", "tok_version", "config", "mup")}
	return meta
