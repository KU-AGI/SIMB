# Speech tokenizer: DualCodec (12.5 Hz, 1 semantic + 7 acoustic codebooks) with a w2v-BERT 2.0
# semantic encoder. Speech inputs are encoded to semantic tokens; generated speech (all 8 codebooks)
# is decoded to a 24 kHz waveform. Model code adapted from DualCodec (https://github.com/jiaqili3/DualCodec,
# MIT License, Copyright (c) 2025 Jiaqi Li / Amphion), which builds on the Descript Audio Codec
# (https://github.com/descriptinc/descript-audio-codec, MIT License). See licenses/ in the weights.
import json
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from einops import rearrange
from safetensors.torch import load_file
from torch.nn.utils import weight_norm


def WNConv1d(*args, **kwargs):
    return weight_norm(nn.Conv1d(*args, **kwargs))


def WNConvTranspose1d(*args, **kwargs):
    return weight_norm(nn.ConvTranspose1d(*args, **kwargs))


@torch.jit.script
def snake(x, alpha):
    shape = x.shape
    x = x.reshape(shape[0], shape[1], -1)
    x = x + (alpha + 1e-9).reciprocal() * torch.sin(alpha * x).pow(2)
    return x.reshape(shape)


class Snake1d(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1, channels, 1))

    def forward(self, x):
        return snake(x, self.alpha)


class ResidualUnit(nn.Module):
    def __init__(self, dim, dilation=1):
        super().__init__()
        pad = ((7 - 1) * dilation) // 2
        self.block = nn.Sequential(
            Snake1d(dim), WNConv1d(dim, dim, kernel_size=7, dilation=dilation, padding=pad),
            Snake1d(dim), WNConv1d(dim, dim, kernel_size=1))

    def forward(self, x):
        y = self.block(x)
        pad = (x.shape[-1] - y.shape[-1]) // 2
        if pad > 0:
            x = x[..., pad:-pad]
        return x + y


class DecoderBlock(nn.Module):
    def __init__(self, input_dim, output_dim, stride):
        super().__init__()
        self.block = nn.Sequential(
            Snake1d(input_dim),
            WNConvTranspose1d(input_dim, output_dim, kernel_size=2 * stride, stride=stride,
                              padding=math.ceil(stride / 2)),
            ResidualUnit(output_dim, 1), ResidualUnit(output_dim, 3), ResidualUnit(output_dim, 9))

    def forward(self, x):
        return self.block(x)


class Decoder(nn.Module):
    def __init__(self, input_channel, channels, rates):
        super().__init__()
        layers = [WNConv1d(input_channel, channels, kernel_size=7, padding=3)]
        for i, stride in enumerate(rates):
            layers.append(DecoderBlock(channels // 2 ** i, channels // 2 ** (i + 1), stride))
        out_dim = channels // 2 ** len(rates)
        layers += [Snake1d(out_dim), WNConv1d(out_dim, 1, kernel_size=7, padding=3), nn.Tanh()]
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


class VectorQuantize(nn.Module):
    """Factorized, l2-normalized VQ (ViT-VQGAN style)."""

    def __init__(self, input_dim, codebook_size, codebook_dim):
        super().__init__()
        self.in_proj = WNConv1d(input_dim, codebook_dim, kernel_size=1)
        self.out_proj = WNConv1d(codebook_dim, input_dim, kernel_size=1)
        self.codebook = nn.Embedding(codebook_size, codebook_dim)

    def forward(self, z):
        z_e = self.in_proj(z)
        enc = F.normalize(rearrange(z_e, "b d t -> (b t) d"))
        cb = F.normalize(self.codebook.weight)
        dist = enc.pow(2).sum(1, keepdim=True) - 2 * enc @ cb.t() + cb.pow(2).sum(1, keepdim=True).t()
        indices = rearrange((-dist).max(1)[1], "(b t) -> b t", b=z.size(0))
        z_q = z_e + (self.decode_code(indices) - z_e)
        return self.out_proj(z_q), indices

    def decode_code(self, indices):
        return F.embedding(indices, self.codebook.weight).transpose(1, 2)


class ResidualVectorQuantize(nn.Module):
    def __init__(self, input_dim, n_codebooks, codebook_size, codebook_dim=8):
        super().__init__()
        self.codebook_size = codebook_size
        self.quantizers = nn.ModuleList(
            [VectorQuantize(input_dim, codebook_size, codebook_dim) for _ in range(n_codebooks)])

    def forward(self, z, n_quantizers=None):
        n_quantizers = len(self.quantizers) if n_quantizers is None else n_quantizers
        z_q, residual, codes = 0, z, []
        for i, q in enumerate(self.quantizers[:n_quantizers]):
            z_q_i, idx = q(residual)
            mask = torch.full((z.shape[0],), fill_value=i, device=z.device) < n_quantizers
            z_q = z_q + z_q_i * mask[:, None, None]
            residual = residual - z_q_i
            codes.append(idx)
        return z_q, torch.stack(codes, dim=1)

    def from_codes(self, codes):
        z_q = 0.0
        for i in range(codes.shape[1]):
            z_q = z_q + self.quantizers[i].out_proj(self.quantizers[i].decode_code(codes[:, i, :]))
        return z_q


class ConvNeXtBlock(nn.Module):
    """Causal 1D ConvNeXt block."""

    def __init__(self, dim, intermediate_dim):
        super().__init__()
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=7, padding=0, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, intermediate_dim)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(intermediate_dim, dim)

    def forward(self, x):
        y = self.dwconv(F.pad(x, (6, 0))).transpose(1, 2)
        y = self.pwconv2(self.act(self.pwconv1(self.norm(y)))).transpose(1, 2)
        return x + y


class DAC(nn.Module):
    """Acoustic branch (decoder side only: speech inputs are consumed as semantic tokens)."""

    def __init__(self, encoder_dim, encoder_rates, decoder_dim, decoder_rates, n_codebooks, codebook_size):
        super().__init__()
        latent_dim = encoder_dim * (2 ** len(encoder_rates))
        self.quantizer = ResidualVectorQuantize(latent_dim, n_codebooks, codebook_size)
        self.decoder = Decoder(latent_dim, decoder_dim, decoder_rates)

    def decode_from_codes(self, acoustic_codes, semantic_latent):
        return self.decoder(self.quantizer.from_codes(acoustic_codes) + semantic_latent)


class DualCodec(nn.Module):
    def __init__(self, encoder_dim=32, encoder_rates=(4, 5, 6, 8, 2), decoder_dim=1536,
                 decoder_rates=(2, 8, 6, 5, 4), n_codebooks=7, codebook_size=4096,
                 semantic_codebook_size=16384, convnext_dim=768, convnext_layers=4,
                 semantic_downsample_factor=4):
        super().__init__()
        self.semantic_downsample_factor = semantic_downsample_factor
        self.dac = DAC(encoder_dim, list(encoder_rates), decoder_dim, list(decoder_rates), n_codebooks, codebook_size)
        self.convnext_encoder = nn.Sequential(
            WNConv1d(1024, convnext_dim, kernel_size=1),
            *[ConvNeXtBlock(convnext_dim, 2048) for _ in range(convnext_layers)])
        self.semantic_vq = ResidualVectorQuantize(convnext_dim, 1, semantic_codebook_size)
        self.convnext_decoder = nn.Sequential(
            *[ConvNeXtBlock(convnext_dim, 2048) for _ in range(convnext_layers)],
            WNConv1d(convnext_dim, 1024, kernel_size=1))


class SpeechCodec(nn.Module):
    """Waveform (24 kHz) <-> DualCodec tokens: semantic [B, T] in [0, 16384), acoustic [B, 7, T] in [0, 4096)."""

    def __init__(self, codec_dir):
        super().__init__()
        from transformers import SeamlessM4TFeatureExtractor, Wav2Vec2BertModel
        with open(os.path.join(codec_dir, "config.json")) as f:
            cfg = json.load(f)
        self.dualcodec = DualCodec(**cfg["dualcodec"])
        weights = load_file(os.path.join(codec_dir, "dualcodec.safetensors"))
        self.dualcodec.load_state_dict({k: v for k, v in weights.items() if not k.startswith("dac.encoder.")})
        w2v_dir = os.path.join(codec_dir, "w2v-bert-2.0")
        self.semantic_model = Wav2Vec2BertModel.from_pretrained(w2v_dir)
        self.feature_extractor = SeamlessM4TFeatureExtractor.from_pretrained(w2v_dir)
        stats = load_file(os.path.join(codec_dir, "semantic_stats.safetensors"))
        self.register_buffer("semantic_mean", stats["mean"])
        self.register_buffer("semantic_std", stats["std"])
        self.semantic_layer = cfg["semantic_hidden_state_index"]
        self.silence_semantic = cfg["silence_semantic"]
        self.requires_grad_(False)
        self.eval()

    @property
    def device(self):
        return self.semantic_mean.device

    @torch.no_grad()
    def encode(self, audio):
        """audio: [1, 1, T] float at 24 kHz -> semantic tokens [1, T'] (12.5 frames per second)."""
        dev = self.device
        audio = audio.to(dev)
        audio_16k = torchaudio.functional.resample(audio, 24000, 16000)
        inp = self.feature_extractor(audio_16k.float().cpu(), sampling_rate=16000, return_tensors="pt")
        feats = inp["input_features"][0].unsqueeze(0).to(dev)
        mask = inp["attention_mask"][0].unsqueeze(0).to(dev)
        dc = self.dualcodec
        with torch.autocast(device_type=dev.type, dtype=torch.float16):
            hid = self.semantic_model(input_features=feats, attention_mask=mask,
                                      output_hidden_states=True).hidden_states[self.semantic_layer]
            feat = ((hid - self.semantic_mean) / self.semantic_std).transpose(1, 2)
            feat = F.avg_pool1d(feat, dc.semantic_downsample_factor, dc.semantic_downsample_factor)
            _, codes = dc.semantic_vq(dc.convnext_encoder(feat))
        return codes.squeeze(1).long().clamp(0, dc.semantic_vq.codebook_size - 1)

    @torch.no_grad()
    def semantic_embedding(self, semantic):
        """Continuous semantic features [B, T, 768] from semantic codes (codebook lookup + projection)."""
        sem = semantic.to(self.device).long().clamp(0, self.dualcodec.semantic_vq.codebook_size - 1)
        return self.dualcodec.semantic_vq.from_codes(sem.unsqueeze(1)).permute(0, 2, 1).float()

    @torch.no_grad()
    def decode(self, semantic, acoustic):
        """semantic [B, T], acoustic [B, 7, T] -> waveform [B, 1, T * 1920] at 24 kHz."""
        dc, dev = self.dualcodec, self.device
        sem = semantic.to(dev).clamp(0, dc.semantic_vq.codebook_size - 1).unsqueeze(1)
        ac = acoustic.to(dev).clamp(0, dc.dac.quantizer.codebook_size - 1)
        with torch.autocast(device_type=dev.type, dtype=torch.float16):
            latent = dc.convnext_decoder(dc.semantic_vq.from_codes(sem))
            audio = dc.dac.decode_from_codes(ac, latent)
        return audio.float()
