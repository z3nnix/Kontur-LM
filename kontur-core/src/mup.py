import math

import torch
from torch import nn

def apply_muP_init(model, skip_prefixes=("mixer",)):
	for name, m in model.named_modules():
		if any(p in name for p in skip_prefixes):
			continue
		if isinstance(m, nn.Linear):
			with torch.no_grad():
				m.weight.normal_(0.0, 1.0 / math.sqrt(m.in_features))
				if m.bias is not None:
					m.bias.zero_()
		elif isinstance(m, nn.Embedding):
			with torch.no_grad():
				m.weight.normal_(0.0, 1.0)
	return model

def _fan_in_of(model, param_name):
	root = param_name.split(".weight")[0].split(".bias")[0]
	mod = model.get_submodule(root) if root else None
	if isinstance(mod, nn.Linear):
		return mod.in_features
	if isinstance(mod, nn.Embedding):
		return mod.embedding_dim
	return None

def muP_param_groups(model, base_lr, skip_prefixes=("mixer",)):
	groups = []
	for name, p in model.named_parameters():
		if not p.requires_grad:
			continue
		if any(pfx in name for pfx in skip_prefixes):
			groups.append({"params": [p], "lr": base_lr, "scale": 1.0, "name": "mixer_ref"})
			continue
		if name.startswith(("lm_head", "emb")):
			groups.append({"params": [p], "lr": base_lr, "scale": 1.0, "name": "output_emb"})
			continue
		fan_in = _fan_in_of(model, name)
		scale = (1.0 / fan_in) if fan_in else 1.0
		groups.append({"params": [p], "lr": base_lr * scale, "scale": scale, "name": "hidden"})
	return groups
