"""Speech-to-image: generate an image from a spoken prompt."""
import argparse

from simb import SIMB

ap = argparse.ArgumentParser()
ap.add_argument("--speech", default="assets/prompt.wav", help="spoken prompt (any sample rate, mono or stereo)")
ap.add_argument("--out", default="s2i.png")
ap.add_argument("--weights", default="KU-AGI/SIMB", help="Hugging Face repo id or local folder")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--cfg-scale", type=float, default=3.0)
args = ap.parse_args()

model = SIMB.from_pretrained(args.weights)
image, _ = model.generate_image(args.speech, seed=args.seed, cfg_scale=args.cfg_scale)
image.save(args.out)
print(f"saved {args.out}")
