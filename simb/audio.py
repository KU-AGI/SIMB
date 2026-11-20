import torch
import torchaudio

SAMPLE_RATE = 24000


def load_speech(path):
    """Load a speech file as a mono [1, T] float waveform at 24 kHz."""
    wav, sr = torchaudio.load(path)
    if wav.shape[0] > 1:
        wav = wav.mean(0, keepdim=True)
    return torchaudio.functional.resample(wav, sr, SAMPLE_RATE)


def trim_silence(wav, sr=SAMPLE_RATE, frame_ms=20, rel_db=-40.0, pad_ms=120, min_keep_ms=200):
    """Trim leading/trailing silence of a 1-D waveform: keep from the first to the last 20 ms frame
    whose RMS is within 40 dB of the loudest frame, plus a 120 ms margin."""
    x = wav.detach().float().cpu().reshape(-1)
    if x.numel() == 0:
        return x
    fl = max(1, int(sr * frame_ms / 1000))
    n = x.numel() // fl
    if n < 2:
        return x
    rms = x[: n * fl].reshape(n, fl).pow(2).mean(dim=1).clamp_min(1e-12).sqrt()
    db = 20.0 * torch.log10(rms / rms.max().clamp_min(1e-12))
    voiced = (db > rel_db).nonzero(as_tuple=True)[0]
    if voiced.numel() == 0:
        return x
    pad = int(sr * pad_ms / 1000)
    s = max(0, int(voiced[0]) * fl - pad)
    e = min(x.numel(), (int(voiced[-1]) + 1) * fl + pad)
    out = x[s:e]
    return x if out.numel() < int(sr * min_keep_ms / 1000) else out


def save_speech(path, wav, sr=SAMPLE_RATE):
    torchaudio.save(path, wav.reshape(1, -1).float().cpu(), sr)
