"""Image-to-speech: describe an image in speech."""
import argparse

from PIL import Image

from simb import SIMB
from simb.audio import save_speech, trim_silence

ap = argparse.ArgumentParser()
ap.add_argument("--image", default="assets/i2s_image.jpg")
ap.add_argument("--out", default="i2s.wav")
ap.add_argument("--weights", default="KU-AGI/SIMB", help="Hugging Face repo id or local folder")
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

model = SIMB.from_pretrained(args.weights)
wav, _, _ = model.generate_speech(Image.open(args.image), seed=args.seed)
save_speech(args.out, trim_silence(wav))   # the model always emits a 20 s grid; drop trailing silence
print(f"saved {args.out}")
