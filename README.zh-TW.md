# whisper-draft

幫 Whisper 模型訓練一個小幫手，讓它寫字變快。小幫手（draft model，草稿模型）先猜接下來幾個字，Whisper 一次檢查完，只留下它同意的，所以每個字還是由 Whisper 決定。這個做法叫推測解碼（speculative decoding）。

[Breeze-ASR-25-draft](https://huggingface.co/Maxkuo/Breeze-ASR-25-draft) 的完整訓練方法就在這裡，它讓 [Breeze-ASR-25](https://huggingface.co/MediaTek-Research/Breeze-ASR-25) 在 RTX 3060 Ti 上的解碼快 2.7 到 3.5 倍。訓練不需要逐字稿，草稿模型學的是 Whisper 自己寫出來的內容。

[English](README.md) · [訓練說明（英文）](docs/training.md) · [訓練好的模型，PyTorch](https://huggingface.co/Maxkuo/Breeze-ASR-25-draft) · [訓練好的模型，MLX](https://huggingface.co/Maxkuo/Breeze-ASR-25-draft-mlx)

## 成績

[![Breeze-ASR-25 在 RTX 3060 Ti 上，不用與使用草稿模型](docs/media/rtx3060ti-k5.gif)](https://huggingface.co/Maxkuo/Breeze-ASR-25-draft/blob/main/demo-rtx3060ti-k5.mp4)

上面是一場 10 分鐘的四人會議（AliMeeting，訓練完全沒用過這個語料），照實際時間重播：不用草稿模型 35.6 秒，每輪猜 5 個 16.0 秒。20 個窗有 18 個輸出完全相同，另外 2 個差 1～3 個字，原因是 float16 的捨入會讓分數幾乎一樣的兩個字互換。顯示卡用電 1.29 和 0.67 瓦時。這裡的時間含編碼器，細節見[影片](https://huggingface.co/Maxkuo/Breeze-ASR-25-draft/blob/main/demo-rtx3060ti-k5.mp4)。

下面是 Breeze-ASR-25 在 NVIDIA GeForce RTX 3060 Ti 上的解碼時間（float16），用 `whisper-draft try` 量，每段錄音 3 分鐘，都沒有拿來訓練，每個數字是三次以上的中位數。編碼器的時間沒有算進去，有沒有草稿模型都一樣。

| 錄音 | 不用 | 每輪猜 2 個 | 每輪猜 5 個 |
|---|---|---|---|
| 中文會議，遠距離收音 | 8.5 秒 | 4.1 秒，2.1 倍 | 3.1 秒，**2.7 倍** |
| 立法院質詢 | 10.6 秒 | 4.7 秒，2.3 倍 | 3.4 秒，**3.1 倍** |
| 英文議會演講 | 8.2 秒 | 3.4 秒，2.4 倍 | 2.3 秒，**3.5 倍** |
| 英文法說會 | 7.6 秒 | 3.3 秒，2.3 倍 | 2.2 秒，**3.4 倍** |

360 個窗的文字全部相同，但這不是保證。一次讀好幾個字時，float16 的捨入會有一點不同，分數幾乎一樣的兩個字可能互換。

這些數字是一次只處理一個 30 秒的窗、用一般的 PyTorch 跑的，多檢查幾個 token 幾乎不花時間。換成更快的引擎，或是一次處理很多窗，好處會變小：在 Apple Silicon 上，每輪猜 2 個是快 1.6 到 1.9 倍。

## 試用

```bash
uv venv && uv pip install --torch-backend=auto git+https://github.com/maxkuo-gc/whisper-draft
source .venv/bin/activate
hf download Maxkuo/Breeze-ASR-25-draft --local-dir breeze-draft
whisper-draft try audio.wav --model MediaTek-Research/Breeze-ASR-25 --draft breeze-draft --language zh
```

它會把同一個檔案解碼兩次，一次不用、一次使用草稿模型，再印出時間、文字相同的窗數和轉錄內容。第一次執行會下載 Breeze-ASR-25。需要 Python 3.11 到 3.13，可以讀 WAV、FLAC、OGG、MP3。

如果 Python 一找顯示卡就當掉，把 `--torch-backend=auto` 換成 `cu128` 再裝一次。我們在 Windows 的 WSL 裝到 PyTorch 2.16（CUDA 13.2）時遇過。

## 幫你的 Whisper 訓練一個

每種來源的錄音各放一個子資料夾，例如 `audio/meetings/`、`audio/talks/`。之後要轉什麼樣的錄音，就拿什麼樣的來訓練。接著執行：

```bash
MODEL=MediaTek-Research/Breeze-ASR-25       # 也可以換成你自己微調的 Whisper
whisper-draft label    --model $MODEL --language zh --audio audio --out labels
whisper-draft features --model $MODEL --labels labels --out features
whisper-draft train    --model $MODEL --features features --out my-draft
whisper-draft evaluate --model $MODEL --features features --draft my-draft
whisper-draft try test.wav --model $MODEL --draft my-draft --language zh
```

1. **label**：讓 Whisper 把錄音從頭轉到尾。
2. **features**：存下草稿模型看得到的東西，包括編碼器的輸出，以及解碼器在每個 token 的四份狀態。
3. **train**：訓練草稿模型。Whisper 不會被改動，也不佔顯示記憶體。
4. **evaluate**：每種來源留一段沒有拿來訓練的錄音，算 Whisper 每輪平均前進幾個 token。
5. **try**：實際解碼，量時間。

跟 large-v2 一樣大的模型，8 GB 的 NVIDIA 顯示卡就夠用。公開的那個模型用了 91 小時的錄音，第 2 步的檔案佔 66 GB，在 RTX 3060 Ti 上訓練 2.5 小時。資料怎麼準備、每一步花多久、試過哪些設計，都寫在 [docs/training.md](docs/training.md)（英文）。

## 運作方式

Whisper 每確定一個 token，草稿模型會拿到四樣東西：解碼器在那個位置的最後狀態、解碼器中間三層的狀態、那個 token，以及編碼器的輸出。它用兩個小區塊猜出下一個 token，再把猜的結果放回去猜下一個。每個區塊只有對聲音的注意力和一層前饋網路，沒有自注意力，所以不用存快取。兩個區塊一開始是 Whisper 解碼器最後兩層的複本，選字也直接用 Whisper 的詞向量。

配 Breeze-ASR-25 的版本有 4,750 萬個參數，是 Breeze 的 3%。

## 接到自己的程式

`train` 會寫出 `model.safetensors` 和 `config.json`。在 Apple Silicon 上，用 [MLX 版](https://huggingface.co/Maxkuo/Breeze-ASR-25-draft-mlx)的 `draft.py` 來載入，同一個檔案改名成 `weights.safetensors` 就能讀。

```python
import torch
from whisper_draft.model import Draft

draft = Draft.load("my-draft", "cuda", torch.float16)
words = whisper.get_output_embeddings().weight  # whisper：你的 WhisperForConditionalGeneration
audio = draft.encode_audio(encoder_output)  # 每個 30 秒的窗一次
guesses = draft.guess(states, token, 5, audio, words)  # 每輪一次
```

[speculate.py](src/whisper_draft/speculate.py) 的 `decode_window` 是完整的解碼迴圈，只有 35 行左右，可以從它改起。

## 限制

* 草稿模型只能配訓練時用的那一個 Whisper。微調過的 Whisper 要自己再訓練一個。
* transformers 的 `assistant_model` 不能直接用它，vLLM 也還不支援編碼器加解碼器這類模型的推測解碼（2026 年 12 月），要自己寫解碼迴圈來呼叫。
* 同時解碼好幾個窗時，加速會變小，因為多檢查的 token 比較花時間。在 Apple Silicon 上一次處理兩個窗時，每輪猜 1 個最快。
* 解碼器大的模型才划算。Breeze-ASR-25 的解碼器有 32 層，多跑兩個小區塊不算什麼。小型的 Whisper，或解碼器只有 4 層的 large-v3-turbo，大概不會變快。
* 只支援每次選分數最高的字（greedy），也只支援多語言的 Whisper。
* `try` 是用來量速度的，不是轉錄工具：它固定每 30 秒切一刀，也不寫時間戳。

## 授權

程式碼是 [Apache-2.0](LICENSE)，其中一部分照 [openai/whisper](https://github.com/openai/whisper) 的做法寫，見 [NOTICE](NOTICE)。Breeze-ASR-25-draft 的權重是 CC BY-SA 4.0。示範動畫裡有 AliMeeting 錄音的轉錄文字，所以也是 CC BY-SA 4.0。自己訓練時，請先確認錄音和 Whisper 模型的授權。
