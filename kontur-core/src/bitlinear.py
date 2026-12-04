import torch
from torch import nn
from torch.nn import functional as F

class BitLinear(nn.Linear):
	def __init__(self, in_features, out_features, bias=False, eps=1e-5):
		super().__init__(in_features, out_features, bias=bias)
		self.eps = eps

	def forward(self, x):
		w = self.weight
		scale = w.abs().mean()
		w_q = torch.clamp(torch.round(w / (scale + self.eps)), -1.0, 1.0)
		w_q_scaled = scale * w_q
		w_ste = w + (w_q_scaled - w).detach()

		s = 127.0 / (x.abs().amax(dim=-1, keepdim=True) + self.eps)
		xq = torch.clamp(torch.round(x * s), -128.0, 127.0)
		x_deq = xq / s
		x_ste = x + (x_deq - x).detach()

		return F.linear(x_ste, w_ste, self.bias)

def apply_bitlinear(model, skip_substrings=("lm_head", "f_proj", "g_proj")):
	def repl(parent, prefix):
		for name, child in list(parent.named_children()):
			full = (prefix + "." + name) if prefix else name
			if isinstance(child, BitLinear):
				continue
			if isinstance(child, nn.Linear) and not isinstance(child, BitLinear):
				if any(sub in full for sub in skip_substrings):
					continue
				new = BitLinear(child.in_features, child.out_features, bias=child.bias is not None)
				with torch.no_grad():
					new.weight.copy_(child.weight)
					if child.bias is not None:
						new.bias.copy_(child.bias)
				new = new.to(child.weight.device, child.weight.dtype)
				setattr(parent, name, new)
			else:
				repl(child, full)

	repl(model, "")
	return model
