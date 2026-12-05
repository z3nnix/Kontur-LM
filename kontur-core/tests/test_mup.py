import math
import sys
import unittest

import torch

sys.path.insert(0, "kontur-core/src")

from kontur_core import KonturCore
from mup import apply_muP_init, muP_param_groups

def _scale_map(model, groups):
	out = {}
	for g in groups:
		for p in g["params"]:
			out[id(p)] = (g["scale"], g["weight_decay"])
	return out

class TestMuP(unittest.TestCase):
	def _model(self, d_model, d_ff, n_heads):
		return KonturCore(n_vocab=256, d_model=d_model, n_layers=1, n_heads=n_heads, d_head=32, d_ff=d_ff)

	def test_init_scales_with_base_width(self):
		model = self._model(128, 256, 4)
		apply_muP_init(model, base_width=64, base_d_ff=128)
		hidden = model.blocks[0].ffn.gate.weight
		mixer = model.blocks[0].mixer.q_proj.weight
		head = model.lm_head.weight
		emb = model.emb.weight
		head_dim_proj = model.blocks[0].mixer.f_proj[1].weight
		self.assertAlmostEqual(float(hidden.detach().std()), 1.0 / math.sqrt(64), places=2)
		self.assertAlmostEqual(float(mixer.detach().std()), 1.0 / math.sqrt(64), places=2)
		self.assertAlmostEqual(float(head.detach().std()), 1.0 / math.sqrt(64), places=2)
		self.assertAlmostEqual(float(emb.detach().std()), 1.0, places=1)
		self.assertAlmostEqual(float(head_dim_proj.detach().std()), 1.0 / math.sqrt(32), places=2)

	def test_base_width_groups_are_unscaled(self):
		model = self._model(64, 128, 2)
		apply_muP_init(model, base_width=64, base_d_ff=128)
		groups = muP_param_groups(model, 3e-3, 0.1, base_width=64, base_d_ff=128)
		for g in groups:
			self.assertEqual(g["scale"], 1.0)
			self.assertAlmostEqual(g["lr"], 3e-3)
		by_id = _scale_map(model, groups)
		named = dict(model.named_parameters())
		self.assertEqual(by_id[id(named["emb.weight"])][1], 0.0)
		self.assertEqual(by_id[id(named["blocks.0.norm1.weight"])][1], 0.0)
		self.assertEqual(by_id[id(named["blocks.0.mixer.A_log"])][1], 0.0)
		self.assertEqual(by_id[id(named["blocks.0.mixer.dt_bias"])][1], 0.0)
		self.assertAlmostEqual(by_id[id(named["blocks.0.ffn.gate.weight"])][1], 0.1)

	def test_width_groups_scale_like_mup(self):
		model = self._model(128, 256, 4)
		apply_muP_init(model, base_width=64, base_d_ff=128)
		groups = muP_param_groups(model, 1e-3, 0.1, base_width=64, base_d_ff=128)
		by_id = _scale_map(model, groups)
		named = dict(model.named_parameters())
		self.assertAlmostEqual(by_id[id(named["blocks.0.ffn.gate.weight"])][0], 0.5)
		self.assertAlmostEqual(by_id[id(named["blocks.0.ffn.down.weight"])][0], 0.5)
		self.assertAlmostEqual(by_id[id(named["blocks.0.mixer.q_proj.weight"])][0], 0.5)
		self.assertEqual(by_id[id(named["blocks.0.mixer.f_proj.1.weight"])][0], 1.0)
		self.assertEqual(by_id[id(named["lm_head.weight"])][0], 1.0)
		self.assertEqual(by_id[id(named["emb.weight"])][0], 1.0)

if __name__ == "__main__":
	unittest.main()
