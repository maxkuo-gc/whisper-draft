# whisper-draft

Make a Whisper model write faster by training a small helper for it. The helper, called a draft model, guesses the next few tokens. Whisper checks all the guesses in one step and keeps only those it agrees with, so Whisper still decides every token. This is speculative decoding.

This repository contains the complete training recipe of [Breeze-ASR-25-draft](https://huggingface.co/Maxkuo/Breeze-ASR-25-draft), which makes [Breeze-ASR-25](https://huggingface.co/MediaTek-Research/Breeze-ASR-25) decode 2.7 to 3.5 times as fast on an RTX 3060 Ti. You need no transcripts: the draft model learns from what Whisper itself writes.

[繁體中文](README.zh-TW.md) · [Training guide](docs/training.md) · [Released model, PyTorch](https://huggingface.co/Maxkuo/Breeze-ASR-25-draft) · [Released model, MLX](https://huggingface.co/Maxkuo/Breeze-ASR-25-draft-mlx)

## Results

[![Breeze-ASR-25 on an RTX 3060 Ti, without and with the draft model](docs/media/rtx3060ti-k5.gif)](https://huggingface.co/Maxkuo/Breeze-ASR-25-draft/blob/main/demo-rtx3060ti-k5.mp4)

Ten minutes of a four-person meeting from AliMeeting, a corpus not used for training, replayed in real time: 35.6 s without the draft model and 16.0 s with 5 guesses per round. 18 of the 20 windows gave identical output; in the other two, one to three characters differ, because float16 rounding can swap two almost tied tokens. The card used 1.29 Wh and 0.67 Wh. These times include the audio encoder; the [video](https://huggingface.co/Maxkuo/Breeze-ASR-25-draft/blob/main/demo-rtx3060ti-k5.mp4) has the details.

Decoding time of Breeze-ASR-25 on an NVIDIA GeForce RTX 3060 Ti in float16, measured with `whisper-draft try` on 3-minute clips. The clips were not used for training. Each number is the median of three or more runs. The audio encoder takes the same time with and without a draft model and is not included.

| Clip | Without draft | 2 guesses | 5 guesses |
|---|---|---|---|
| Mandarin meeting, far-field | 8.5 s | 4.1 s, 2.1x | 3.1 s, **2.7x** |
| Mandarin, legislature in Taiwan | 10.6 s | 4.7 s, 2.3x | 3.4 s, **3.1x** |
| English parliament speech | 8.2 s | 3.4 s, 2.4x | 2.3 s, **3.5x** |
| English earnings call | 7.6 s | 3.3 s, 2.3x | 2.2 s, **3.4x** |

All 360 windows gave the same tokens with and without the draft model. That is not guaranteed: reading several tokens at once rounds float16 numbers differently, so two choices that are almost tied can swap.

These numbers are for one 30-second window at a time in plain PyTorch, where checking a few more tokens costs almost nothing. In a faster engine or with larger batches the gain is smaller: on Apple Silicon we measured 1.6 to 1.9 times with 2 guesses.

## Try it

```bash
uv venv && uv pip install --torch-backend=auto git+https://github.com/maxkuo-gc/whisper-draft
source .venv/bin/activate
hf download Maxkuo/Breeze-ASR-25-draft --local-dir breeze-draft
whisper-draft try audio.wav --model MediaTek-Research/Breeze-ASR-25 --draft breeze-draft --language zh
```

This decodes the file twice, without and with the draft model, and prints the time, the number of identical windows and the text. The first run downloads Breeze-ASR-25. Python 3.11 to 3.13. WAV, FLAC, OGG and MP3 files work.

If Python crashes as soon as it looks for the GPU, install with `--torch-backend=cu128` instead of `auto`. We saw this with PyTorch 2.16 for CUDA 13.2 on Windows with WSL.

## Train one for your Whisper model

Put the audio in one subfolder per corpus, for example `audio/meetings/` and `audio/talks/`. Use the kind of recordings you want to speed up. Then:

```bash
MODEL=MediaTek-Research/Breeze-ASR-25       # or your own fine-tuned Whisper
whisper-draft label    --model $MODEL --language zh --audio audio --out labels
whisper-draft features --model $MODEL --labels labels --out features
whisper-draft train    --model $MODEL --features features --out my-draft
whisper-draft evaluate --model $MODEL --features features --draft my-draft
whisper-draft try test.wav --model $MODEL --draft my-draft --language zh
```

1. **label** lets Whisper transcribe the recordings from start to end.
2. **features** stores what the draft model will see: the encoder output and four of the decoder's states for every token.
3. **train** trains the draft model. Whisper stays frozen and takes no GPU memory.
4. **evaluate** counts how many tokens Whisper advances per round, on one recording of each corpus that was not trained on.
5. **try** measures real decoding.

An NVIDIA GPU with 8 GB is enough for a model of the size of large-v2. The released model took 91 hours of audio, 66 GB of disk space for the features and 2.5 hours of training on an RTX 3060 Ti. [docs/training.md](docs/training.md) covers the data, the time each step takes and what we learned about the design.

## How it works

After Whisper accepts a token, the draft model gets Whisper's final decoder state at that position, the states after three layers in the middle of the decoder, the token itself, and the encoder output. Two small blocks with cross-attention and a feed-forward layer turn this into a guess for the next token, and the guess goes back in to make the one after it. There is no self-attention and therefore no cache. The blocks start as copies of Whisper's last two decoder layers, and tokens are picked with Whisper's own embedding matrix.

For Breeze-ASR-25 this is 47.5 million parameters, 3% of the size of Breeze.

## Use it in your own code

`train` writes `model.safetensors` and `config.json`. On Apple Silicon, use `draft.py` from the [MLX version](https://huggingface.co/Maxkuo/Breeze-ASR-25-draft-mlx): it reads the same file under the name `weights.safetensors`.

```python
import torch
from whisper_draft.model import Draft

draft = Draft.load("my-draft", "cuda", torch.float16)
words = whisper.get_output_embeddings().weight  # whisper: your WhisperForConditionalGeneration
audio = draft.encode_audio(encoder_output)  # once per 30-second window
guesses = draft.guess(states, token, 5, audio, words)  # once per round
```

`decode_window` in [speculate.py](src/whisper_draft/speculate.py) is a complete decoding loop in about 35 lines and a good place to start from.

## Limits

* A draft model works only with the Whisper checkpoint it was trained for. A fine-tuned Whisper needs its own.
* It is not an `assistant_model` for transformers, and vLLM has no speculative decoding for encoder-decoder models (December 2026). You need a decoding loop that calls it.
* The gain shrinks when several windows are decoded together, because checking extra tokens then costs more. With two windows at once on Apple Silicon, 1 guess was the best.
* It pays off for a large decoder. Breeze-ASR-25 has 32 decoder layers, so two blocks are cheap next to it. Expect little or nothing for small models and for large-v3-turbo, which has only four decoder layers.
* Greedy decoding only, and multilingual checkpoints only.
* `try` is a measurement and not a transcription tool: it cuts the audio into fixed 30-second windows and writes no timestamps.

## License

The code is [Apache-2.0](LICENSE); parts of it follow [openai/whisper](https://github.com/openai/whisper), see [NOTICE](NOTICE). The weights of Breeze-ASR-25-draft are CC BY-SA 4.0, and so is the demo, which shows transcripts of AliMeeting audio. If you train your own, check the licenses of your audio and of your Whisper checkpoint.
