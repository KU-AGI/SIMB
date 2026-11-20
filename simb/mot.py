"""Mixture-of-Transformers backbone of SIMB.

Two experts run side by side, layer by layer:
  * VL expert     : the Janus-Pro-7B language model (frozen, hidden 4096, 32 heads).
  * speech expert : the first 30 layers of Qwen2.5-3B (hidden 2048, 16 query / 2 key-value heads).

Each expert self-attends in its own space. A stream reads the other stream through per-layer
key/value bridges that project the other stream's normalized hidden states into its own
key/value space (head_dim 128 on both sides). A bridge is B(H) = W H + MLP(W H), where W is a
frozen linear projection and the MLP is trained. Bridges are pathway specific:

  * s2i : speech -> VL keys/values  (speech-to-image and spoken VQA)
  * i2s : VL -> speech keys/values  (image-to-speech)
  * vqa : VL -> speech keys/values  (spoken VQA)

For every attention call the keys are laid out as [own stream | other stream]; a direction
that is not used by a task is masked with -inf (its key/value block is all zeros).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

NEG_INF = float("-inf")


# ----------------------------------------------------------------------------- building blocks

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        dtype = x.dtype
        x = x.to(torch.float32)
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x.to(dtype)


class GatedMLP(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden, bias=False)
        self.up_proj = nn.Linear(dim, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, dim, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


def rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat([-x2, x1], dim=-1)


class VLRotary(nn.Module):
    """Llama-style RoPE computed on the fly from position ids (VL expert, theta 1e4).
    inv_freq is kept in bf16, as in the trained model."""

    def __init__(self, head_dim, base):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.int64, device="cpu").float() / head_dim))
        self.register_buffer("inv_freq", inv_freq.to(torch.bfloat16), persistent=False)

    @torch.no_grad()
    def forward(self, x, pos):
        inv = self.inv_freq[None, :, None].float().expand(pos.shape[0], -1, 1)
        with torch.autocast(device_type=x.device.type, enabled=False):
            freqs = (inv.float() @ pos[:, None, :].float()).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos, sin = emb.cos(), emb.sin()
        # [B, T, D] -> [B, 1, T, D]
        return cos.to(x.dtype).unsqueeze(1), sin.to(x.dtype).unsqueeze(1)


class SpeechRotary(nn.Module):
    """Qwen2-style RoPE with a precomputed table (speech expert, theta 1e6).
    The table is computed in fp32 on CPU and stored in bf16, as in the trained model."""

    def __init__(self, head_dim, base, max_positions):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.int64, device="cpu").float() / head_dim))
        t = torch.arange(max_positions, dtype=torch.int64, device="cpu").type_as(inv_freq)
        emb = torch.cat([torch.outer(t, inv_freq)] * 2, dim=-1)
        self.register_buffer("cos_table", emb.cos().to(torch.bfloat16), persistent=False)
        self.register_buffer("sin_table", emb.sin().to(torch.bfloat16), persistent=False)

    def forward(self, x, pos):
        return self.cos_table[pos].to(x.dtype).unsqueeze(1), self.sin_table[pos].to(x.dtype).unsqueeze(1)


def rope_rotate(x, cos, sin):
    return (x * cos) + (rotate_half(x) * sin)


def repeat_kv(x, n):
    if n == 1:
        return x
    b, h, t, d = x.shape
    return x[:, :, None].expand(b, h, n, t, d).reshape(b, h * n, t, d)


def attend(q, k, v, mask, head_dim):
    """Masked attention with the math SDPA kernel (the kernel the model was evaluated with)."""
    from torch.nn.attention import SDPBackend, sdpa_kernel
    with sdpa_kernel([SDPBackend.MATH], set_priority=True):
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=1.0 / math.sqrt(head_dim))


class Bridge(nn.Module):
    """Key/value bridge B(H) = W H + MLP(W H): frozen linear W plus a trained two-layer residual MLP."""

    def __init__(self, in_dim, out_dim, hidden):
        super().__init__()
        self.base = nn.Linear(in_dim, out_dim, bias=False)
        self.mlp = nn.Sequential(nn.Linear(out_dim, hidden, bias=False), nn.GELU(),
                                 nn.Linear(hidden, out_dim, bias=False))

    def forward(self, x):
        y = self.base(x)
        return y + self.mlp(y)


class Expert(nn.Module):
    """Pre-norm decoder block of one expert (attention projections + gated MLP)."""

    def __init__(self, hidden, n_heads, n_kv_heads, head_dim, mlp_hidden, qkv_bias, eps, rope):
        super().__init__()
        self.n_heads, self.n_kv_heads, self.head_dim = n_heads, n_kv_heads, head_dim
        self.input_layernorm = RMSNorm(hidden, eps)
        self.q_proj = nn.Linear(hidden, n_heads * head_dim, bias=qkv_bias)
        self.k_proj = nn.Linear(hidden, n_kv_heads * head_dim, bias=qkv_bias)
        self.v_proj = nn.Linear(hidden, n_kv_heads * head_dim, bias=qkv_bias)
        self.o_proj = nn.Linear(n_heads * head_dim, hidden, bias=False)
        self.post_attention_layernorm = RMSNorm(hidden, eps)
        self.mlp = GatedMLP(hidden, mlp_hidden)
        self.rope = rope   # shared rotary module (not saved)

    def qkv(self, x, pos):
        b, t, _ = x.shape
        q = self.q_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        cos, sin = self.rope(x, pos)
        return rope_rotate(q, cos, sin), rope_rotate(k, cos, sin), v

    def rotate_keys(self, k, ref, pos):
        cos, sin = self.rope(ref, pos)
        return rope_rotate(k, cos, sin)

    def repeat(self, k, v):
        n = self.n_heads // self.n_kv_heads
        return repeat_kv(k, n), repeat_kv(v, n)

    def output(self, attn, residual):
        b, h, t, d = attn.shape
        h_ = residual + self.o_proj(attn.transpose(1, 2).contiguous().view(b, t, h * d))
        return h_ + self.mlp(self.post_attention_layernorm(h_))


class LayerBridges(nn.Module):
    def __init__(self, vl_hidden, sp_hidden, vl_kv_dim, sp_kv_dim, s2i_hidden, i2s_hidden):
        super().__init__()
        self.s2i_k = Bridge(sp_hidden, vl_kv_dim, s2i_hidden)
        self.s2i_v = Bridge(sp_hidden, vl_kv_dim, s2i_hidden)
        self.i2s_k = Bridge(vl_hidden, sp_kv_dim, i2s_hidden)
        self.i2s_v = Bridge(vl_hidden, sp_kv_dim, i2s_hidden)
        self.vqa_k = Bridge(vl_hidden, sp_kv_dim, i2s_hidden)
        self.vqa_v = Bridge(vl_hidden, sp_kv_dim, i2s_hidden)


# ----------------------------------------------------------------------------- masks

def _causal(n, ref):
    return torch.triu(torch.full((n, n), NEG_INF, dtype=ref.dtype, device=ref.device), diagonal=1)


def build_masks(ref, b, t_vl, t_sp, vl_reads_speech, speech_reads_vl, vl_bidirectional, speech_bidirectional):
    """Additive masks for the two attentions of a layer.
    VL queries   attend [VL (t_vl) | speech (t_sp)];  speech queries attend [speech (t_sp) | VL (t_vl)].
    The conditioning stream of a task is bidirectional, the generated stream is causal."""
    m_vl = ref.new_zeros(b, 1, t_vl, t_vl + t_sp)
    m_vl[:, :, :, :t_vl] = 0.0 if vl_bidirectional else _causal(t_vl, ref)
    if not vl_reads_speech:
        m_vl[:, :, :, t_vl:] = NEG_INF
    m_sp = ref.new_zeros(b, 1, t_sp, t_sp + t_vl)
    m_sp[:, :, :, :t_sp] = _causal(t_sp, ref)
    if not speech_reads_vl:
        m_sp[:, :, :, t_sp:] = NEG_INF
    if speech_bidirectional:
        m_sp[:, :, :, :t_sp] = 0.0
    return m_vl, m_sp


# ----------------------------------------------------------------------------- MoT layer / model

class MoTLayer(nn.Module):
    def __init__(self, vl, speech, bridges):
        super().__init__()
        self.vl, self.speech, self.bridges = vl, speech, bridges

    def _cross_kv(self, src_norm, bridge_k, bridge_v, n_kv_heads, head_dim, key_expert, ref, pos):
        """Keys/values of the other stream as seen by this stream (zeros when the read is disabled)."""
        b, t, _ = src_norm.shape
        if bridge_k is None:
            z = src_norm.new_zeros(b, n_kv_heads, t, head_dim)
            return z, z
        k = bridge_k(src_norm).view(b, t, n_kv_heads, head_dim).transpose(1, 2)
        v = bridge_v(src_norm).view(b, t, n_kv_heads, head_dim).transpose(1, 2)
        return key_expert.rotate_keys(k, ref, pos), v

    @torch.no_grad()
    def prefill(self, vl_h, sp_h, route, cache_stream):
        """Full forward over both streams. Returns new hiddens and the cache for `cache_stream`
        ('vl': the VL stream keeps growing, 'speech': the speech stream keeps growing)."""
        vl_e, sp_e = self.vl, self.speech
        b, t_vl, _ = vl_h.shape
        t_sp = sp_h.shape[1]
        pos_vl = torch.arange(t_vl, device=vl_h.device).unsqueeze(0).expand(b, -1)
        pos_sp = torch.arange(t_sp, device=sp_h.device).unsqueeze(0).expand(b, -1)
        vl_n, sp_n = vl_e.input_layernorm(vl_h), sp_e.input_layernorm(sp_h)
        q_vl, k_vl, v_vl = vl_e.qkv(vl_n, pos_vl)
        q_sp, k_sp, v_sp = sp_e.qkv(sp_n, pos_sp)

        # speech reads VL: VL hidden -> speech K/V, keys rotated at VL positions with the VL RoPE
        rk, rv = route.read_vl(self.bridges)
        vlr_k, vlr_v = self._cross_kv(vl_n, rk, rv, sp_e.n_kv_heads, sp_e.head_dim, vl_e, vl_n, pos_vl)
        # VL reads speech: speech hidden -> VL K/V, keys rotated at speech positions with the speech RoPE
        rk, rv = route.read_speech(self.bridges)
        spr_k, spr_v = self._cross_kv(sp_n, rk, rv, vl_e.n_kv_heads, vl_e.head_dim, sp_e, sp_n, pos_sp)

        k_vl, v_vl = vl_e.repeat(k_vl, v_vl)
        spr_k, spr_v = vl_e.repeat(spr_k, spr_v)
        k_sp, v_sp = sp_e.repeat(k_sp, v_sp)
        vlr_k, vlr_v = sp_e.repeat(vlr_k, vlr_v)

        m_vl, m_sp = build_masks(vl_h, b, t_vl, t_sp, route.vl_reads_speech, route.speech_reads_vl,
                                 route.vl_bidirectional, route.speech_bidirectional)
        vl_attn = attend(q_vl, torch.cat([k_vl, spr_k], 2), torch.cat([v_vl, spr_v], 2), m_vl, vl_e.head_dim)
        sp_attn = attend(q_sp, torch.cat([k_sp, vlr_k], 2), torch.cat([v_sp, vlr_v], 2), m_sp, sp_e.head_dim)
        vl_out = vl_e.output(vl_attn, vl_h)
        sp_out = sp_e.output(sp_attn, sp_h)

        if cache_stream == "speech":
            read_row = vl_h.new_zeros(b, 1, 1, t_vl)
            if not route.speech_reads_vl:
                read_row[:] = NEG_INF
            cache = {"self_k": k_sp, "self_v": v_sp, "cross_k": vlr_k, "cross_v": vlr_v, "read_row": read_row}
        else:
            read_row = vl_h.new_zeros(b, 1, 1, t_sp)
            if not route.vl_reads_speech:
                read_row[:] = NEG_INF
            cache = {"self_k": k_vl, "self_v": v_vl, "cross_k": spr_k, "cross_v": spr_v,
                     "self_row": vl_h.new_zeros(b, 1, 1, t_vl), "read_row": read_row}
        return vl_out, sp_out, cache

    @torch.no_grad()
    def step(self, h, pos, cache, stream):
        """One new token of the growing stream (h: [B, 1, H], pos: [B, 1] absolute position)."""
        e = self.vl if stream == "vl" else self.speech
        n = e.input_layernorm(h)
        q, k, v = e.qkv(n, pos)
        k, v = e.repeat(k, v)
        cache["self_k"] = torch.cat([cache["self_k"], k], 2)
        cache["self_v"] = torch.cat([cache["self_v"], v], 2)
        b = h.shape[0]
        t_self = cache["self_k"].shape[2]
        row = h.new_zeros(b, 1, 1, t_self + cache["cross_k"].shape[2])
        if stream == "vl":
            cache["self_row"] = torch.cat([cache["self_row"], cache["self_row"].new_zeros(b, 1, 1, 1)], 3)
            row[:, :, :, :t_self] = cache["self_row"]
        row[:, :, :, t_self:] = cache["read_row"]
        attn = attend(q, torch.cat([cache["self_k"], cache["cross_k"]], 2),
                      torch.cat([cache["self_v"], cache["cross_v"]], 2), row, e.head_dim)
        return e.output(attn, h)


class Route:
    """Which bridges and attention directions a task uses."""

    def __init__(self, vl_reads_speech, speech_reads_vl, vl_bidirectional, speech_bidirectional,
                 speech_bridge=None, vl_bridge=None):
        self.vl_reads_speech, self.speech_reads_vl = vl_reads_speech, speech_reads_vl
        self.vl_bidirectional, self.speech_bidirectional = vl_bidirectional, speech_bidirectional
        self.speech_bridge, self.vl_bridge = speech_bridge, vl_bridge

    def read_speech(self, br):
        if not self.vl_reads_speech:
            return None, None
        return getattr(br, self.speech_bridge + "_k"), getattr(br, self.speech_bridge + "_v")

    def read_vl(self, br):
        if not self.speech_reads_vl:
            return None, None
        return getattr(br, self.vl_bridge + "_k"), getattr(br, self.vl_bridge + "_v")


# speech condition -> image tokens: VL causal, reads the (bidirectional) speech through the s2i bridge
ROUTE_S2I = Route(vl_reads_speech=True, speech_reads_vl=False, vl_bidirectional=False,
                  speech_bidirectional=True, speech_bridge="s2i")
# image condition -> speech tokens: VL prompt bidirectional, speech causal, reads VL through the i2s bridge
ROUTE_I2S = Route(vl_reads_speech=False, speech_reads_vl=True, vl_bidirectional=True,
                  speech_bidirectional=False, vl_bridge="i2s")
# image + spoken question -> text: VL causal reads speech (s2i bridge); speech is bidirectional and
# reads the image/prompt prefix through the vqa bridge
ROUTE_VQA = Route(vl_reads_speech=True, speech_reads_vl=True, vl_bidirectional=False,
                  speech_bidirectional=True, speech_bridge="s2i", vl_bridge="vqa")


class MoT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        v, s = cfg["vl"], cfg["speech"]
        vl_hd = v["hidden_size"] // v["num_attention_heads"]
        sp_hd = s["hidden_size"] // s["num_attention_heads"]
        self.vl_rope = VLRotary(vl_hd, v["rope_theta"])
        self.speech_rope = SpeechRotary(sp_hd, s["rope_theta"], s["max_position_embeddings"])
        self.embed_tokens = nn.Embedding(v["vocab_size"], v["hidden_size"])
        layers = []
        for _ in range(cfg["num_layers"]):
            vl = Expert(v["hidden_size"], v["num_attention_heads"], v["num_key_value_heads"], vl_hd,
                        v["intermediate_size"], False, v["rms_norm_eps"], self.vl_rope)
            sp = Expert(s["hidden_size"], s["num_attention_heads"], s["num_key_value_heads"], sp_hd,
                        s["intermediate_size"], True, s["rms_norm_eps"], self.speech_rope)
            br = LayerBridges(v["hidden_size"], s["hidden_size"], v["num_key_value_heads"] * vl_hd,
                              s["num_key_value_heads"] * sp_hd, cfg["bridge_hidden_s2i"], cfg["bridge_hidden_i2s"])
            layers.append(MoTLayer(vl, sp, br))
        self.layers = nn.ModuleList(layers)
        self.vl_norm = RMSNorm(v["hidden_size"], v["rms_norm_eps"])
        self.lm_head = nn.Linear(v["hidden_size"], v["vocab_size"], bias=False)
        self.speech_norm = nn.LayerNorm(s["hidden_size"])

    @torch.no_grad()
    def prefill(self, vl_embeds, speech_embeds, route, cache_stream):
        vl_h, sp_h, caches = vl_embeds, speech_embeds, []
        for layer in self.layers:
            vl_h, sp_h, c = layer.prefill(vl_h, sp_h, route, cache_stream)
            caches.append(c)
        return self.vl_norm(vl_h), self.speech_norm(sp_h), caches

    @torch.no_grad()
    def step(self, embed, position, caches, stream):
        """Decode one token of `stream` at absolute position `position` (int)."""
        pos = torch.full((embed.shape[0], 1), int(position), dtype=torch.long, device=embed.device)
        h = embed
        for layer, c in zip(self.layers, caches):
            h = layer.step(h, pos, c, stream)
        return self.vl_norm(h) if stream == "vl" else self.speech_norm(h)
