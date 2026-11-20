"""Spoken visual question answering: image + spoken question -> text answer."""
import argparse

from PIL import Image

from simb import SIMB

ap = argparse.ArgumentParser()
ap.add_argument("--image", default="assets/vqa_image.jpg")
ap.add_argument("--speech", default="assets/question.wav", help="spoken question")
ap.add_argument("--options", default=None,
                help='optional text after the spoken question, e.g. "A. One\\nB. Two\\nAnswer with the option\'s letter '
                     'from the given choices directly."')
ap.add_argument("--weights", default="KU-AGI/SIMB", help="Hugging Face repo id or local folder")
args = ap.parse_args()

model = SIMB.from_pretrained(args.weights)
options = args.options.replace("\\n", "\n") if args.options else None
print(model.answer(Image.open(args.image), args.speech, text_suffix=options))
