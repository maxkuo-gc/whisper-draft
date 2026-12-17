# Training guide

## What it costs

| | Breeze-ASR-25-draft |
|---|---|
| Audio | 91 hours, 11,039 training windows of up to 30 seconds |
| `label` | about 70x real time, 5.4 GB of GPU memory with 8 recordings side by side |
| `features` | 5 windows per second, 66 GB of disk space (6 MB per window) |
| `train` | about 18,400 steps (10 epochs, batch size 6), 2.5 hours, 3.6 GB of GPU memory and, for a moment, 6 GB of main memory |

All on one NVIDIA GeForce RTX 3060 Ti with 8 GB. Put `features` on an SSD: every training step reads 35 MB.

`label` and `features` skip recordings that are done, so an interrupted run can be started again with the same command. They stop with a message when a folder was made with another model, another language or other audio. `train` starts from the beginning.

Check the setup first. With 3.3 hours of audio and `--epochs 4`, all five steps took about 10 minutes. The loss went from 6.5 over the first 100 steps to 4.7 over the second 100. Such a short run shows only that everything works: the draft model is of no use yet, as the table shows.

## How much audio you need

Tokens per round on the same two recordings, an AISHELL-4 meeting and a VoxPopuli recording, which none of the runs was trained on. The smaller runs used part of the audio of the released model.

| Audio | Steps | Training time | Mandarin meeting, 1 / 2 / 5 guesses | English speeches, 1 / 2 / 5 guesses |
|---|---|---|---|---|
| 3.3 hours, 4 epochs | 208 | 1 minute | 1.14 / 1.15 / 1.15 | 1.41 / 1.48 / 1.50 |
| 29 hours, 10 epochs | 5,860 | 33 minutes | 1.69 / 2.13 / 2.88 | 1.86 / 2.61 / 4.25 |
| 91 hours, 10 epochs (released model) | 18,400 | 2.5 hours | 1.82 / 2.47 / 3.77 | 1.89 / 2.66 / 4.49 |

The second run already made decoding about twice as fast with 2 guesses. It had 8 hours of meetings where the released model had 17. If you care about one kind of audio, get more of that kind.

## Your data

* **No transcripts are needed, and human transcripts would not help.** The draft model has to predict what Whisper writes, including its mistakes.
* **Use the kind of audio you will transcribe, in every language you need.** Our first version had 48 hours of Mandarin and 2 hours of English. With 41 more hours of English and more epochs, the tokens per round on held-out English rose by 19 to 27% with 2 guesses, and on Mandarin meetings by 3 to 6%.
* **One subfolder per corpus.** The last recording of each is held out, and `evaluate` reports up to 40 of its windows on one line per corpus. A corpus with a single recording is only trained on.
* **Join short clips with `--join 15`.** This puts the clips of a folder, in name order, into recordings of about 15 minutes. A clip of 5 seconds would fill one sixth of a window, and real recordings do not look like that. Files of 30 seconds or more are never joined.
* **More than one language:** `--language` is what Whisper is told, so use the value you will use when transcribing. To use different values, run `label` once per language with separate `--audio` folders and the same `--out`. Give the corpora different names, for example `audio-zh/meetings-zh/` and `audio-en/meetings-en/`.
* Hidden files and files that cannot be read are skipped.
* Files with several channels are averaged into one.
* Check the licenses. Three corpora of the released model are CC BY-SA 4.0, so its weights are too.

## What we learned

`evaluate` counts the average number of tokens Whisper advances per round; without a draft model this is 1. It leaves out the round that reads the prompt, so it shows a few percent more than `try`.

Average tokens per round with 5 guesses on four Mandarin meetings that were not trained on. The rows above the last one saw the same 50 hours of audio for 4 epochs, and each design was trained once.

| Design | Parameters | Tokens per round |
|---|---|---|
| No training: look up what followed the last tokens earlier in the text | | 1.14–1.19 |
| 2 blocks that guess 5 tokens at once | 54 M | 2.23–2.93 |
| 1 block, one guess after the other | 21 M | 2.30–3.12 |
| 2 blocks, one guess after the other | 41 M | 2.57–3.44 |
| ... and with three middle layers of Whisper's decoder | 48 M | 2.75–3.67 |
| ... and with seven middle layers | 54 M | 2.70–3.66 |
| ... with three middle layers, 10 epochs, 41 more hours of English (released) | 48 M | **3.02–3.92** |

* **Reading the middle of the decoder helps, and three layers are enough.** They cost nothing at run time, because Whisper computes them anyway.
* **Train longer before you make it bigger.** A third block gained 2 to 4% and makes every guess slower. Ten epochs instead of four gained about the same with no cost at run time.
* **Measure how many guesses to use.** More guesses mean more tokens per round, but every guess costs time in the draft model and in Whisper. With one window at a time on an RTX 3060 Ti, each further guess helped up to 5, and the step from 4 to 5 was small. With two windows at a time on Apple Silicon, 1 was the best. `whisper-draft try --guesses` measures it.
* **Timestamps are hard to guess.** They come in steps of 0.02 seconds. In our first version the first guess was right for 71 to 83% of the text tokens and for 46 to 56% of the timestamps.

## How close is this to the released model?

This package is a cleaned-up version of the scripts that trained Breeze-ASR-25-draft, with the same design, loss, schedule and defaults. The file format is identical: `Draft.load` reads the released weights. A rerun gives a close model and not the same file, because the order of the audio and the rounding differ, and because the original run used only the first channel of the AISHELL-4 meetings.
