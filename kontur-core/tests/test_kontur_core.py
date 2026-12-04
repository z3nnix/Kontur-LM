import sys
import unittest

import torch

sys.path.insert(0, "kontur-core/src")

from kontur_core import KonturBlock, KonturCore, RMSNorm, SwiGLU

DEV = "cuda" if torch.cuda.is_available() else "cpu"

class TestKonturCore(unittest.TestCase):
	def test_rmsnorm_unit(self):
		n = RMSNorm(8).to(DEV)
		x = torch.randn(4, 8, device=DEV)
		y = n(x)
		rms = y.float().pow(2).mean(-1).sqrt()
		self.assertTrue(torch.allclose(rms, torch.ones_like(rms), atol=1e-2))

	def test_swiglu_shape(self):
		f = SwiGLU(64, 128).to(DEV)
		self.assertEqual(f(torch.randn(2, 5, 64, device=DEV)).shape, (2, 5, 64))

	def test_block_shape(self):
		b = KonturBlock(64, 2, 32, 128).to(DEV)
		self.assertEqual(b(torch.randn(2, 16, 64, device=DEV)).shape, (2, 16, 64))

	def test_model_shape(self):
		m = KonturCore(n_vocab=128, d_model=64, n_layers=2, n_heads=2, d_head=32, d_ff=128).to(DEV)
		self.assertEqual(m(torch.randint(0, 128, (2, 16), device=DEV)).shape, (2, 16, 128))

	def test_chunkwise_matches_recurrent(self):
		torch.manual_seed(0)
		a = KonturBlock(64, 2, 32, 128, layer_idx=0).to(DEV).eval()
		b = KonturBlock(64, 2, 32, 128, layer_idx=0).to(DEV).eval()
		b.load_state_dict(a.state_dict())
		a.mixer.mode = "chunk"
		b.mixer.mode = "fused_recurrent"
		x = torch.randn(1, 128, 64, device=DEV)
		with torch.no_grad():
			oa = a.mixer(a.norm1(x))[0]
			ob = b.mixer(b.norm1(x))[0]
		self.assertTrue(torch.allclose(oa, ob, atol=2e-2, rtol=2e-2), float((oa - ob).abs().max()))

if __name__ == "__main__":
	unittest.main()
