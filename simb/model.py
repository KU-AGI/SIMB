"""SIMB inference: speech-to-image (S2I), image-to-speech (I2S) and spoken visual question answering ((I+S)2T)."""
import json
import os

import torch
import torch.nn as nn
from PIL import Image
from safetensors import safe_open
from torchvision import transforms

from .audio import load_speech, trim_silence
from .codec import SpeechCodec
from .janus import GenHead, MlpProjector, VisionTower, VQDecoder
from .mot import MoT, ROUTE_I2S, ROUTE_S2I, ROUTE_VQA


def resolve_path(name_or_path):
    """Local folder, or a Hugging Face repo id downloaded to the local cache."""
    if os.path.isdir(name_or_path):
        return name_or_path
    from huggingface_hub import snapshot_download
    return snapshot_download(name_or_path)


def sample_image_token(logits, temperature, top_k):
    """Temperature + top-k sampling over [B, V] logits."""
    l = logits / max(temperature, 1e-6)
    if top_k and top_k > 0:
        kth = torch.topk(l, top_k, dim=-1).values[:, -1:]
        l = l.masked_fill(l < kth, float("-inf"))
    probs = torch.softmax(l, dim=-1).nan_to_num(0.0).clamp_min(0.0)
    s = probs.sum(-1, keepdim=True)
    probs = torch.where(s < 1e-10, torch.ones_like(probs) / probs.size(-1), probs / s)
    return torch.multinomial(probs, 1).squeeze(1)


def sample_speech_token(logits, temperature, top_k):
    """Temperature + top-k sampling over a 1-D logit vector."""
    logits = logits / temperature
    if top_k and top_k > 0:
        kth = torch.topk(logits, min(int(top_k), logits.size(-1))).values[..., -1, None]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    return torch.multinomial(torch.softmax(logits, dim=-1), num_samples=1).squeeze(-1)


class SIMB(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        v, s = cfg["mot"]["vl"], cfg["mot"]["speech"]
        sp = cfg["speech"]
        self.vision_model = VisionTower()
        self.aligner = MlpProjector(1024, v["hidden_size"])
        self.gen_vision_model = VQDecoder(cfg["image"]["codebook_size"], cfg["image"]["codebook_dim"])
        self.gen_embed = nn.Embedding(cfg["image"]["codebook_size"], cfg["image"]["codebook_dim"])
        self.gen_aligner = MlpProjector(cfg["image"]["codebook_dim"], v["hidden_size"])
        self.gen_head = GenHead(v["hidden_size"], v["hidden_size"], cfg["image"]["codebook_size"])
        self.mot = MoT(cfg["mot"])
        h = s["hidden_size"]
        # DualCodec semantic features (768) -> speech-expert input
        self.speech_input_proj = nn.Sequential(nn.Linear(sp["semantic_feature_dim"], h), nn.GELU(), nn.Linear(h, h))
        # learned "no speech" condition, used as the unconditional branch of classifier-free guidance
        self.speech_null_condition = nn.Parameter(torch.zeros(h))
        # delay-pattern speech tokens: 1 semantic + 7 acoustic codebooks
        self.semantic_embed = nn.Embedding(sp["semantic_vocab_size"], h)
        self.acoustic_embeds = nn.ModuleList(
            [nn.Embedding(sp["acoustic_vocab_size"], h) for _ in range(sp["num_codebooks"] - 1)])
        self.speech_heads = nn.ModuleList(
            [nn.Linear(h, sp["semantic_vocab_size"], bias=False)]
            + [nn.Linear(h, sp["acoustic_vocab_size"], bias=False) for _ in range(sp["num_codebooks"] - 1)])
        self.codec = None
        self.tokenizer = None

    # ------------------------------------------------------------------ loading

    @classmethod
    def from_pretrained(cls, name_or_path="KU-AGI/SIMB", device="cuda"):
        from transformers import AutoTokenizer
        path = resolve_path(name_or_path)
        with open(os.path.join(path, "config.json")) as f:
            cfg = json.load(f)
        with torch.device("meta"):
            model = cls(cfg)
        with open(os.path.join(path, "model.safetensors.index.json")) as f:
            shards = sorted(set(json.load(f)["weight_map"].values()))
        state = {}
        for shard in shards:
            with safe_open(os.path.join(path, shard), framework="pt", device=str(device)) as f:
                for k in f.keys():
                    state[k] = f.get_tensor(k)
        model.load_state_dict(state, strict=True, assign=True)
        model.requires_grad_(False)
        model.to(device).eval()
        model.codec = SpeechCodec(os.path.join(path, "codec")).to(device)
        model.tokenizer = AutoTokenizer.from_pretrained(path)
        model._setup_prompts()
        return model

    @property
    def device(self):
        return self.speech_null_condition.device

    def _ids(self, text):
        return torch.tensor(self.tokenizer.encode(text, add_special_tokens=False), dtype=torch.long, device=self.device)

    def _setup_prompts(self):
        tok, p = self.tokenizer, self.cfg["prompts"]
        t = lambda i: torch.tensor([i], dtype=torch.long, device=self.device)
        self.bos, self.eos = t(tok.bos_token_id), t(tok.eos_token_id)
        self.pad_id = tok.pad_token_id
        self.boi = t(tok.convert_tokens_to_ids("<begin_of_image>"))
        self.eoi = t(tok.convert_tokens_to_ids("<end_of_image>"))
        self.assistant = self._ids("\n\n<|Assistant|>:")
        sys_prompt = p["system"] + "\n\n"
        self.user_s2i = self._ids("<|User|>: " + p["s2i"])
        self.user_i2s = self._ids(sys_prompt + "<|User|>: " + p["i2s"])
        self.user_vqa = self._ids(sys_prompt + "<|User|>: " + p["vqa"])
        self.image_pad = torch.full((self.cfg["image"]["num_tokens"],), self.pad_id, dtype=torch.long, device=self.device)

    # ------------------------------------------------------------------ encoders

    def encode_speech(self, wav):
        """Waveform [1, T] at 24 kHz -> semantic tokens [1, 240] on the fixed 20 s grid.
        Edge silence is trimmed before encoding and the grid is filled with the codec's silence token,
        exactly as in training."""
        grid = self.cfg["speech"]["grid_frames"]
        sem = self.codec.encode(trim_silence(wav.reshape(-1)).reshape(1, 1, -1).to(self.device))[:, :grid]
        n = sem.shape[1]
        if n < grid:
            sem = torch.cat([sem, sem.new_full((1, grid - n), self.codec.silence_semantic)], 1)
        return sem

    def speech_condition(self, semantic):
        """Speech-expert input for a speech condition: projected semantic features, padded by the
        delay-pattern length (num_codebooks - 1 frames)."""
        feats = self.codec.semantic_embedding(semantic)
        emb = self.speech_input_proj(feats.to(self.device))
        k = self.cfg["speech"]["num_codebooks"]
        return torch.cat([emb, emb.new_zeros(emb.size(0), k - 1, emb.size(-1))], dim=1)

    def preprocess_image(self, image):
        """PIL image -> [1, 3, 384, 384] in [0, 1]."""
        size = self.cfg["image"]["size"]
        tfm = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor()])
        return tfm(image.convert("RGB")).unsqueeze(0).to(self.device)

    def encode_image(self, images):
        """[B, 3, H, W] in [0, 1] -> SigLIP features projected to the VL input space [B, 576, 4096]."""
        size = self.cfg["image"]["size"]
        x = torch.nn.functional.interpolate(images.float(), size=(size, size), mode="bilinear", align_corners=False)
        mean = torch.tensor([0.5, 0.5, 0.5], device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
        std = torch.tensor([0.5, 0.5, 0.5], device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
        return self.aligner(self.vision_model((x - mean) / std))

    def _vl_embeds(self, ids, image_feats=None, image_start=None):
        emb = self.mot.embed_tokens(ids).clone()
        if image_feats is not None:
            n = image_feats.shape[1]
            emb[0, image_start:image_start + n] = image_feats[0].to(emb.dtype)
        return emb

    # ------------------------------------------------------------------ S2I

    @torch.no_grad()
    def generate_image(self, speech, seed=0, cfg_scale=None, temperature=None, top_k=None):
        """Spoken prompt (wav path or [1, T] waveform at 24 kHz) -> (PIL image, image tokens [576])."""
        g = self.cfg["generation"]["s2i"]
        cfg_scale = g["cfg_scale"] if cfg_scale is None else cfg_scale
        temperature = g["temperature"] if temperature is None else temperature
        top_k = g["top_k"] if top_k is None else top_k
        wav = load_speech(speech) if isinstance(speech, str) else speech
        n_img = self.cfg["image"]["num_tokens"]
        torch.manual_seed(seed)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            cond = self.speech_condition(self.encode_speech(wav))
            prefix = torch.cat([self.bos, self.user_s2i, self.assistant, self.boi]).unsqueeze(0)
            boi_pos = prefix.shape[1] - 1
            vl = self._vl_embeds(prefix)
            cond = cond.to(vl.dtype)
            use_cfg = float(cfg_scale) != 1.0
            if use_cfg:   # batch = [conditional, unconditional (learned null speech)]
                null = self.speech_null_condition.to(cond.dtype).view(1, 1, -1).expand_as(cond)
                vl, cond = torch.cat([vl, vl]), torch.cat([cond, null])

            def guided(h):
                lg = self.gen_head(h.float())
                return lg[1:] + float(cfg_scale) * (lg[:1] - lg[1:]) if use_cfg else lg

            out, _, caches = self.mot.prefill(vl, cond, ROUTE_S2I, cache_stream="vl")
            tokens = torch.zeros(1, n_img, dtype=torch.long, device=self.device)
            tokens[:, 0] = sample_image_token(guided(out[:, -1, :]), temperature, top_k)
            for t in range(1, n_img):
                e = self.gen_aligner(self.gen_embed(tokens[:, t - 1])).to(vl.dtype).unsqueeze(1)
                if use_cfg:
                    e = torch.cat([e, e])
                h = self.mot.step(e, boi_pos + t, caches, "vl")
                tokens[:, t] = sample_image_token(guided(h[:, 0, :]), temperature, top_k)
            grid = self.cfg["image"]["grid"]
            pix = self.gen_vision_model.decode_code(tokens.to(torch.int), grid)
        pix = pix.float().cpu().numpy().transpose(0, 2, 3, 1)
        img = ((pix + 1) / 2 * 255).clip(0, 255).astype("uint8")
        return Image.fromarray(img[0]), tokens[0]

    # ------------------------------------------------------------------ I2S

    @torch.no_grad()
    def generate_speech(self, image, seed=0, temperature=None, top_k=None):
        """PIL image -> (waveform [1, T] at 24 kHz, semantic tokens [240], acoustic tokens [7, 240])."""
        g = self.cfg["generation"]["i2s"]
        temperature = g["temperature"] if temperature is None else temperature
        top_k = g["top_k"] if top_k is None else top_k
        sp = self.cfg["speech"]
        n_cb, n_frames = sp["num_codebooks"], sp["grid_frames"]
        n_steps = n_frames + n_cb - 1          # delay pattern: codebook k is shifted by k steps
        images = self.preprocess_image(image)
        torch.manual_seed(seed)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            feats = self.encode_image(images)
            ids = torch.cat([self.bos, self.user_i2s, self.boi, self.image_pad, self.eoi,
                             self.assistant, self.eos]).unsqueeze(0)
            vl = self._vl_embeds(ids, feats, image_start=1 + self.user_i2s.numel() + 1)
            start = vl.new_zeros(1, 1, self.semantic_embed.embedding_dim)
            _, sp_out, caches = self.mot.prefill(vl, start, ROUTE_I2S, cache_stream="speech")
            h = sp_out[:, -1, :]
            grid = torch.zeros(n_cb, n_steps, dtype=torch.long, device=self.device)
            for t in range(n_steps):
                if t > 0:
                    h = self.mot.step(nxt, t, caches, "speech")[:, 0, :]
                col = torch.zeros(n_cb, dtype=torch.long, device=self.device)
                for k, head in enumerate(self.speech_heads):
                    if k <= t < k + n_frames:
                        col[k] = grid[k, t] = sample_speech_token(head(h[0]), temperature, top_k)
                if t == n_steps - 1:
                    break
                nxt = start.new_zeros(1, 1, start.shape[-1])
                for k in range(n_cb):
                    table = self.semantic_embed if k == 0 else self.acoustic_embeds[k - 1]
                    nxt = nxt + table(col[k].view(1, 1)).to(nxt.dtype)
            sem = grid[0, :n_frames]
            ac = torch.stack([grid[k, k:k + n_frames] for k in range(1, n_cb)])
            wav = self.codec.decode(sem.unsqueeze(0), ac.unsqueeze(0))[0]
        return wav.float().cpu().reshape(1, -1), sem, ac

    # ------------------------------------------------------------------ (I+S)2T

    @torch.no_grad()
    def answer(self, image, speech, text_suffix=None, max_new_tokens=None):
        """Image + spoken question -> text answer (greedy).
        `text_suffix` is optional text placed after the spoken question, e.g. multiple-choice options
        ("A. Yes\\nB. No\\nAnswer with the option's letter from the given choices directly.")."""
        max_new_tokens = self.cfg["generation"]["vqa"]["max_new_tokens"] if max_new_tokens is None else max_new_tokens
        wav = load_speech(speech) if isinstance(speech, str) else speech
        images = self.preprocess_image(image)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            cond = self.speech_condition(self.encode_speech(wav))
            feats = self.encode_image(images)
            tail = self._ids("\n" + text_suffix.strip()) if text_suffix else self.bos[:0]
            ids = torch.cat([self.bos, self.user_vqa, self.boi, self.image_pad, self.eoi,
                             tail, self.assistant]).unsqueeze(0)
            vl = self._vl_embeds(ids, feats, image_start=1 + self.user_vqa.numel() + 1)
            out, _, caches = self.mot.prefill(vl, cond.to(vl.dtype), ROUTE_VQA, cache_stream="vl")
            h, n, answer = out[:, -1], ids.shape[1], []
            for step in range(max_new_tokens):
                if step:
                    h = self.mot.step(self.mot.embed_tokens(nt[:, None]), n + step - 1, caches, "vl")[:, 0]
                nt = self.mot.lm_head(h).argmax(-1)
                if int(nt) == int(self.eos):
                    break
                answer.append(int(nt))
        text = self.tokenizer.decode(answer, skip_special_tokens=True).strip()
        if "answer:" in text.lower():
            text = text[text.lower().rfind("answer:") + len("answer:"):].strip()
        return text
