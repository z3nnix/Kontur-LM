import torch
from torch import nn
from torch.nn import functional as F

from fla.layers import GatedDeltaNet2

class RMSNorm(nn.Module):
	def __init__(self, dim, eps=1e-5):
		super().__init__()
		self.eps = eps
		self.weight = nn.Parameter(torch.ones(dim))

	def forward(self, x):
		dtype = x.dtype
		x = x.float()
		x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
		return x.to(dtype) * self.weight

class SwiGLU(nn.Module):
	def __init__(self, d_model, d_ff):
		super().__init__()
		self.gate = nn.Linear(d_model, d_ff, bias=False)
		self.up = nn.Linear(d_model, d_ff, bias=False)
		self.down = nn.Linear(d_ff, d_model, bias=False)

	def forward(self, x):
		return self.down(F.silu(self.gate(x)) * self.up(x))

class KonturBlock(nn.Module):
	def __init__(self, d_model, n_heads, d_head, d_ff, conv_size=4, norm_eps=1e-5, allow_neg_eigval=False, layer_idx=None):
		super().__init__()
		self.norm1 = RMSNorm(d_model, eps=norm_eps)
		self.mixer = GatedDeltaNet2(
			hidden_size=d_model,
			num_heads=n_heads,
			head_dim=d_head,
			mode="chunk",
			use_short_conv=True,
			conv_size=conv_size,
			conv_bias=False,
			norm_eps=norm_eps,
			allow_neg_eigval=allow_neg_eigval,
			layer_idx=layer_idx,
		)
		self.norm2 = RMSNorm(d_model, eps=norm_eps)
		self.ffn = SwiGLU(d_model, d_ff)

	def forward(self, x, **kw):
		x = x + self.mixer(self.norm1(x), **kw)[0]
		x = x + self.ffn(self.norm2(x))
		return x

class KonturCore(nn.Module):
	def __init__(self, n_vocab, d_model=3072, n_layers=32, n_heads=24, d_head=128, d_ff=5120, conv_size=4, norm_eps=1e-5, allow_neg_eigval=False):
		super().__init__()
		self.emb = nn.Embedding(n_vocab, d_model)
		self.blocks = nn.ModuleList([
			KonturBlock(d_model, n_heads, d_head, d_ff, conv_size=conv_size, norm_eps=norm_eps, allow_neg_eigval=allow_neg_eigval, layer_idx=i)
			for i in range(n_layers)
		])
		self.norm = RMSNorm(d_model, eps=norm_eps)
		self.lm_head = nn.Linear(d_model, n_vocab, bias=False)

	def forward(self, tokens, use_checkpoint=False, **kw):
		h = self.emb(tokens)
		for block in self.blocks:
			if use_checkpoint and self.training:
				h = torch.utils.checkpoint.checkpoint(lambda h: block(h, **kw), h, use_reentrant=False)
			else:
				h = block(h, **kw)
		h = self.norm(h)
		return self.lm_head(h)
