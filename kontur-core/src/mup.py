import math

import torch
from torch import nn

def _no_wd(name):
	if name.startswith("emb"):
		return True
	if name.endswith(".bias"):
		return True
	if "norm" in name:
		return True
	if "A_log" in name:
		return True
	if "dt_bias" in name:
		return True
	return False

def _base_fan_in(name, base_width, base_d_ff, fan_in):
	if name.startswith("blocks.") and ".ffn.down." in name:
		return base_d_ff
	if ".f_proj.1" in name or ".g_proj.1" in name:
		return fan_in
	return base_width

def _is_matrix(name, p):
	if p.ndim != 2:
		return False
	if name.startswith("emb"):
		return False
	if name.startswith("lm_head"):
		return False
	return True

def apply_muP_init(model, base_width=None, base_d_ff=None, skip_prefixes=()):
	width = model.emb.embedding_dim
	base_width = int(base_width or width)
	base_d_ff = int(base_d_ff or width)
	old = getattr(model, "_mup_readout_hook", None)
	if old is not None:
		old.remove()
	for name, m in model.named_modules():
		if any(p in name for p in skip_prefixes):
			continue
		if isinstance(m, nn.Linear):
			with torch.no_grad():
				std = 1.0 / math.sqrt(_base_fan_in(name, base_width, base_d_ff, m.in_features))
				m.weight.normal_(0.0, std)
				if m.bias is not None:
					m.bias.zero_()
		elif isinstance(m, nn.Embedding):
			with torch.no_grad():
				m.weight.normal_(0.0, 1.0)
	model._mup_readout_hook = model.lm_head.register_forward_hook(lambda mod, inp, out: out * (base_width / mod.in_features))
	model._mup_base_width = base_width
	model._mup_base_d_ff = base_d_ff
	return model

def muP_param_groups(model, base_lr, base_wd=0.0, base_width=None, base_d_ff=None, decoupled_wd=True):
	width = model.emb.embedding_dim
	base_width = int(base_width or width)
	base_d_ff = int(base_d_ff or width)
	buckets = {}
	for name, p in model.named_parameters():
		if not p.requires_grad:
			continue
		if _is_matrix(name, p):
			wm = p.shape[1] / float(_base_fan_in(name, base_width, base_d_ff, p.shape[1]))
			scale = 1.0 / wm
			wd = 0.0 if _no_wd(name) else (base_wd if decoupled_wd else base_wd * wm)
		else:
			scale = 1.0
			wd = 0.0 if _no_wd(name) else base_wd
		buckets.setdefault((round(scale, 8), wd), []).append(p)
	groups = []
	for (scale, wd), params in buckets.items():
		groups.append({
			"params": params,
			"lr": base_lr * scale,
			"scale": scale,
			"weight_decay": wd,
			"name": "mup_scale%.8g_wd%.8g" % (scale, wd),
		})
	return groups
