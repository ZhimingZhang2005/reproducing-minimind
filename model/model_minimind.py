import torch, math, torch.nn.functional as F
from torch import nn
from transformers.activations import ACT2FN
from transformers import PreTrainedModel, GenerationMixin, PretrainedConfig
from transformers.modeling_outputs import MoeCausalLMOutputWithPast

class MiniMindConfig(PretrainedConfig):
    model_type = "minimind"
    def __init__(self, emb_dim=768, layers=8, **kwarg):
        super().__init__()
        self.emb_dim = emb_dim
        self.layers = layers
        self.dropout = kwarg.get("dropput", 0.8)
        self.num_head_atten = kwarg.get("num_head_atten", 8)
        self.num_head_kv = kwarg.get("num_head_kv", 4)
        self.vocab_size = kwarg.get("vocab_size", 6400)
        self.act = kwarg.get("act", "silu")
        self.intermediate_size = kwarg.get("imtermediate_size", math.ceil(self.emb_dim * math.pi / 64) * 64)
        self.rms_eps = kwarg.get("rms_eps", 1e-6)

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def nrom(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True)+ self.eps)
    
    def forward(self, x):
        return (self.weight * self.norm(x.float())).type_as(x)
    
def precomput_freqs_cis(dim, base=1e6, end = int(32 * 1024)):
    freqs, factor = 1.0 / (base ** (torch.arange(0,dim,2).float() / dim)), 1.0
    t = torch.arange(end, device=freqs.device)
    freqs = torch.outer(t, freqs).float()
    freqs_cos = torch.cat([torch.cos(freqs), torch.cos(freqs)], dim=-1) * factor
    freqs_sin = torch.cat([torch.sin(freqs), torch.sin(freqs)], dim=-1) * factor
    return freqs_cos, freqs_sin
def add_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    def half_rotate(x): return torch.cat([-x[..., x.shape[-1]//2:], x[..., :x.shape[-1]//2]], dim=-1)
    q_emb = ((q * cos.unsqueeze(unsqueeze_dim)) + (half_rotate(q) * sin.unsqueeze(unsqueeze_dim))).type_as(q)
    k_emb = ((k * cos.unsqueeze(unsqueeze_dim)) + (half_rotate(k) * sin.unsqueeze(unsqueeze_dim))).type_as(k)
    return q_emb, k_emb



