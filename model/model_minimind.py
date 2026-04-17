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
        self.head_dim = kwarg.get("head_dim", self.emb_dim // self.num_head_atten)
        self.num_head_kv = kwarg.get("num_head_kv", 4)
        self.vocab_size = kwarg.get("vocab_size", 6400)
        self.act = kwarg.get("act", "silu")
        self.intermediate_size = kwarg.get("imtermediate_size", math.ceil(self.emb_dim * math.pi / 64) * 64)
        self.max_position_embeddings = kwargs.get("max_position_embeddings", 32768)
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

def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    bs, slen, num_key_value_heads, head_dim = x.shape
    if n_rep == 1: return x
    return (x[:, :, :, None, :].expand(bs, slen, num_key_value_heads, n_rep, head_dim).reshape(bs, slen, num_key_value_heads * n_rep, head_dim))
class Attention(nn.Module):
    def __init__(self, config: MiniMindConfig):
        super.__init__()
        self.is_causal = True
        self.emb_dim = config.emb_dim
        self.num_head = config.num_head_atten
        self.num_head_kv = config.num_head_kv
        self.n_rep = self.num_head // self.num_head_kv
        self.head_dim = config.head_dim
        self.proj_q = nn.Linear(self.emb_dim, self.num_head * self.head_dim, bias=False)
        self.proj_k = nn.Linear(self.emb_dim, self.num_head_kv * self.head_dim, bias=False)
        self.proj_v = nn.Linear(self.emb_dim, self.num_head_kv * self.head_dim, bias=False)
        self.proj_o = nn.Linear(self.num_head * self.head_dim, self.emb_dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_eps)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.dropout = config.dropout

    def forward(self, x, positional_embeddings, past_kv=None, use_cache=False, attention_mask=False):
        bsz, seq_len, _ = x.shape
        q, k, v = self.proj_q(x), self.proj_k(x), self.proj_v(x)
        q = q.view(bsz, seq_len, self.num_head, self.head_dim)
        k = k.view(bsz, seq_len, self.num_head_kv, self.head_dim)
        v = v.view(bsz, seq_len, self.num_head_kv, self.head_dim)
        q, k = self.q_norm(q), self.k_norm(k)
        cos, sin = positional_embeddings
        q, k = add_rotary_pos_emb(q, k, cos, sin)
        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=1)
            v = torch.cat([past_kv[1], v], dim=1)
        past_kv = (k, v) if use_cache else None
        q, k, v = (q.transpose(1, 2), repeat_kv(k, self.n_rep).transpose(1, 2), repeat_kv(v, self.n_rep).transpose(1, 2))
        scores = (q @ k.transpose(-1, -2)) / math.sqrt(self.emb_dim)
        if self.is_causal: scores[:, :, :, -seq_len:] += torch.full((seq_len, seq_len), float("-inf"), device=scores.device).triu(1)
        if attention_mask is not None: scores += (1.0 - attention_mask.unsqueeze(1).unsqueeze(2)) * -1e9
        output = self.attn_dropout(F.softmax(scores.float(), dim=-1).type_as(q)) @ v
        output = output.transpose(1, 2).reshape(bsz, seq_len, -1)
        output = self.resid_dropout(self.proj_o(output))
        return output, past_kv
    
class FeedForward(nn.Module):
    def __init__(self, config: MiniMindConfig):
        super.__init__()
        self.intermediate_size = config.intermediate_size
        self.emb_dim = config.emb_dim
        self.gate_proj = nn.Linear(self.emb_dim, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.emb_dim, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.emb_dim,bias=False)
        self.act_fn = ACT2FN[config.act]

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
    

class MiniMindBlock(nn.Module):
    def __init__(self, layer_id, config: MiniMindConfig):
        super.__init__()
        self.atten = Attention(config)
        self.pre_norm = RMSNorm(config.emb_dim, eps=config.rms_eps)
        self.post_norm = RMSNorm(config.emb_dim, eps=config.rms_eps)
        self.mlp = FeedForward(config)

    def forward(self, x, positional_embeddings, past_kv, use_cache, attention_mask):
        residual = x
        output, present_kv = self.atten(self.pre_norm(x), positional_embeddings, past_kv, use_cache, attention_mask)
        output += x
        output += self.mlp(self.post_norm(output))
        return output, present_kv
    
class MiniMindModel(nn.Module):
    def __init__(self, config: MiniMindConfig):
        self.vocab_size, self.emb_dim = config.vocab_size, config.emb_dim
        self.layers = config.layers
        self.embedding = nn.Embedding(self.vocab_size, self.emb_dim)
        self.norm = RMSNorm(self.emb_dim, config.rms_eps)
        self.dropout = nn.Dropout(config.dropout)
        self.layers = nn.ModuleList([MiniMindBlock(i, config) for i in range(self.layers)])
        freqs_cos, freqs_sin = precomput_freqs_cis(dim=config.head_dim, end=config.max_position_embeddings)
        self.register_buffer("freqs_cos", freqs_cos, persistent=False)
        self.register_buffer("freqs_sin", freqs_sin, persistent=False)

    def forward(self, input_ids, attention_mask=None, past_kvs=None, use_cache=False):
        bsz, seq_len, _ = input_ids.shape
        hidden_state = self.dropout(self.embedding(input_ids))
        positional_embeddings = (self.freqs_cos[:seq_len], self.freqs_sin[:seq_len])
        presents = []
        for layer, past_kv in zip(self.layers, past_kvs):
            hidden_state, present = layer(hidden_state, positional_embeddings, past_kv, use_cache, attention_mask)
            presents.append(present)
        
        hidden_state =self.norm(hidden_state)
        return hidden_state, presents



