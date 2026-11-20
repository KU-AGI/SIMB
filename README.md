# SIMB

Official inference code for **SIMB: Self-Improving Cross-Modal Distillation via a Mixture of Bridges without Forgetting**.

SIMB adds speech to a vision-language model without changing it: a frozen Janus-Pro-7B (VL expert) runs side by side with a speech expert (the first 30 layers of Qwen2.5-3B over 12.5 Hz DualCodec tokens) in a Mixture-of-Transformers. In every layer the two experts read each other's keys/values through pathway-specific bridges, B(H) = WH + MLP(WH) with W frozen and the MLP trained, which gives speech-to-image generation (S2I), image-to-speech (I2S) and spoken visual question answering ((I+S)2T) while the VL expert stays bit-identical to Janus-Pro-7B.

## Installation

```bash
git clone https://github.com/KU-AGI/SIMB.git
cd SIMB
pip install torch==2.11.0 torchaudio==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
pip install -e .
```

The first line installs the CUDA 12.6 build of PyTorch. The default PyPI wheel of torch 2.11 is built for CUDA 13 and fails on older drivers with "The NVIDIA driver on your system is too old". For another CUDA version, change `cu126` in the URL (for example `cu128`).

Tested with Python 3.11, CUDA 12.6 and the pinned versions in `requirements.txt`, on one A100 80GB. Inference needs about 26 GB of GPU memory (bf16).

## Weights

Everything needed for inference (SIMB model, Janus-Pro tokenizer and image decoder, DualCodec speech codec with its w2v-BERT 2.0 encoder) is in one Hugging Face repo, [`KU-AGI/SIMB`](https://huggingface.co/KU-AGI/SIMB) (about 24 GB). It is downloaded on first use; no other model is fetched. To use a local copy:

```bash
huggingface-cli download KU-AGI/SIMB --local-dir SIMB-weights
python examples/s2i.py --weights SIMB-weights
```

## Usage

All commands run from the repository root. Each example loads the model (`--weights`, default `KU-AGI/SIMB`), runs one sample from `assets/`, and is deterministic for a given `--seed`.

The samples are examples from the paper: the spoken prompt is from Figure 4 and the spoken question from the appendix.

**Speech-to-image**: `assets/prompt.wav` says "a photo of a red umbrella and a green cow" (spoken GenEval prompt 510).

```bash
python examples/s2i.py --speech assets/prompt.wav --out s2i.png --seed 552
```

Writes `s2i.png` (384x384): a green cow under a red umbrella. Seed 552 is the seed of this prompt in the paper's GenEval run (42 + prompt index).

**Image-to-speech**: `assets/i2s_image.jpg` shows a woman with a surfboard and a dog in the sea.

```bash
python examples/i2s.py --image assets/i2s_image.jpg --out i2s.wav --seed 1
```

Writes `i2s.wav` (24 kHz, about 3 s), a short spoken caption that Whisper transcribes as "a woman and a surfboard in the ocean". Direct image-to-speech captions are short and can contain misarticulated words, and other seeds give other captions.

**Spoken visual question answering**: `assets/question.wav` asks "What is the main object being held by the woman in the red dress in the image?" about `assets/vqa_image.jpg` (SEED-Bench). The answer options are given as text after the spoken question, as in the paper.

```bash
python examples/speech_vqa.py --image assets/vqa_image.jpg --speech assets/question.wav \
    --options "Options: A microphone; A fan; A book; A flower.\nAnswer the question."
```

Prints `A fan`.

**Python API**

```python
from PIL import Image
from simb import SIMB

model = SIMB.from_pretrained("KU-AGI/SIMB")
image, image_tokens = model.generate_image("assets/prompt.wav", seed=552)
wav, semantic, acoustic = model.generate_speech(Image.open("assets/i2s_image.jpg"), seed=1)   # 24 kHz
answer = model.answer(Image.open("assets/vqa_image.jpg"), "assets/question.wav",
                      text_suffix="Options: A microphone; A fan; A book; A flower.\nAnswer the question.")
```

Decoding settings (the ones used for the paper, defaults in `config.json`): S2I samples 576 image tokens with classifier-free guidance scale 3 (the unconditional branch uses a learned null speech condition), temperature 0.3 and top-k 30; I2S samples 8 delay-pattern codebooks for 240 frames (20 s, trailing silence is trimmed by the example) with temperature 0.8 and top-k 30; text answers are greedy (up to 16 tokens). Input speech is edge-trimmed and encoded to DualCodec semantic tokens on a 240-frame grid.

## Licenses

The code in this repository is released under the MIT License. `simb/janus.py` is adapted from [Janus](https://github.com/deepseek-ai/Janus) (MIT) and timm (Apache-2.0), and `simb/codec.py` from [DualCodec](https://github.com/jiaqili3/DualCodec) (MIT) and [Descript Audio Codec](https://github.com/descriptinc/descript-audio-codec) (MIT).

The weights include or are derived from third-party models, each under its own license (copies are in `licenses/` of the weights repo):

- **Janus-Pro-7B**: [DeepSeek License Agreement](https://github.com/deepseek-ai/Janus/blob/main/LICENSE-MODEL), including its use-based restrictions.
- **Qwen2.5-3B** (initialization of the speech expert): [Qwen Research License Agreement](https://huggingface.co/Qwen/Qwen2.5-3B/blob/main/LICENSE), research and evaluation use only. Built with Qwen.
- **DualCodec** ([amphion/dualcodec](https://huggingface.co/amphion/dualcodec)) and **w2v-BERT 2.0** ([facebook/w2v-bert-2.0](https://huggingface.co/facebook/w2v-bert-2.0), MIT).

Sample assets: `assets/i2s_image.jpg` is MS-COCO val2017 image 193674 from Flickr (CC BY 2.0). `assets/vqa_image.jpg` is from SEED-Bench (question 75743), whose images come from CC3M. The two speech files were synthesized with CosyVoice2-0.5B.
