<h1 align="center">cohere-transcribe-2x2-nano</h1>

<p align="center">Cohere's small speech recognition model, with Welsh and Swahili added.</p>

<p align="center"><a href="#use-it">Use it</a> · <a href="#results">Results</a> · <a href="#training">Training</a> · <a href="#licence">Licence</a></p>

A 456M-parameter speech recognition model for 16 languages. It is [Cohere Transcribe 2 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) with two languages added: Welsh and Swahili. Word timestamps, language detection and the clean and verbatim modes of the original are still there.

This is an independent, modified version. It is not made, reviewed or supported by Cohere.

| Build | For | Size | Get it |
|---|---|---:|---|
| Safetensors | Python with transformers | 0.91 GB | [cohere-transcribe-2x2-nano](https://huggingface.co/Lucasgitguy-co/cohere-transcribe-2x2-nano) |
| GGUF | Windows, Linux and Mac | 0.53 GB (Q8_0), 0.94 GB (F16) | [cohere-transcribe-2x2-nano-GGUF](https://huggingface.co/Lucasgitguy-co/cohere-transcribe-2x2-nano-GGUF) |
| MLX 8-bit | Mac with Apple silicon | 0.56 GB | [cohere-transcribe-2x2-nano-MLX](https://huggingface.co/Lucasgitguy-co/cohere-transcribe-2x2-nano-MLX) |

## Use it

### Windows and Linux

```
pip install transcribe-cpp huggingface_hub soundfile
```

```python
import soundfile, transcribe_cpp
from huggingface_hub import hf_hub_download

path = hf_hub_download("Lucasgitguy-co/cohere-transcribe-2x2-nano-GGUF", "cohere-transcribe-2x2-nano-Q8_0.gguf")
audio, rate = soundfile.read("speech.wav", dtype="float32")  # 16 kHz, mono
print(transcribe_cpp.Model(path).session().run(audio, language="cy").text)
```

For an NVIDIA card, use this install line instead. The package for it is not on PyPI, so it needs the extra address:

```
pip install "transcribe-cpp[cu12]" huggingface_hub soundfile --extra-index-url https://handy-computer.github.io/transcribe.cpp/whl/cu12
```

I tested this on Linux with a Tesla T4. Graphics cards on Windows, and AMD or Intel cards, are not tested. Version 0.6.0 of transcribe-cpp is the one I tested.

### Mac

```
pip install git+https://github.com/Blaizzy/mlx-audio
curl -LO https://raw.githubusercontent.com/Gitguy268/cohere-transcribe-2x2-nano/main/mac_transcribe.py
python mac_transcribe.py speech.wav --language cy
```

mlx-audio only accepts Cohere's 14 languages, and this small script adds `cy` and `sw`. `--words` prints word times, `--clean` leaves out fillers.

### Python with transformers

```python
import soundfile
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

name = "Lucasgitguy-co/cohere-transcribe-2x2-nano"
processor = AutoProcessor.from_pretrained(name)
model = AutoModelForSpeechSeq2Seq.from_pretrained(name)
audio, rate = soundfile.read("speech.wav", dtype="float32")  # 16 kHz, mono
inputs = processor.apply_transcription_request([audio], language="cy", transcript_mode="verbatim")
inputs.pop("audio_chunk_index")
out = model.generate(**inputs.to(model.device, dtype=model.dtype))
print(" ".join(t.strip() for t in processor.tokenizer.batch_decode(out, skip_special_tokens=True)))
```

Needs transformers 5.27.1 or newer. The usual `processor.decode(..., audio_chunk_index=...)` refuses `cy` and `sw`, because transformers has its own fixed list of languages; the last line does the same job for one recording.

## Results

Word error rate in percent, lower is better (character error rate for Japanese, Korean and Chinese). Welsh and Swahili use the same test clips and scoring as my [Rumble](https://huggingface.co/Lucasgitguy-co/Rumble-2.3) models.

| Test | Original Nano | Rumble 2.1 | Rumble 2.2 | Rumble 2.3 | 2x2 Nano |
|---|---:|---:|---:|---:|---:|
| Welsh, FLEURS | 103.7 | 38.2 | 36.4 | 33.4 | **28.2** |
| Welsh, Common Voice | 106.3 | 56.0 | 38.3 | 34.0 | **28.5** |
| Swahili, FLEURS | 93.7 | 26.6 | 28.4 | 30.8 | **16.9** |
| Swahili, Common Voice | 111.1 | 47.5 | 42.6 | 44.8 | **23.8** |

More than one word in four is still wrong in Welsh, and in Swahili one in six (FLEURS) to one in four (Common Voice). That is good enough for searching or a first draft, not for subtitles without checking. Numbers can be wrong too: in one test clip "120" came out as "170".

### The 14 original languages

I set a strict limit before training: no original language may get measurably worse on FLEURS. The model fails it for Dutch, Polish, Portuguese and Vietnamese, by 0.4 to 0.7 points. If you only need the original languages, use [Cohere's own model](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano).

<details><summary>All 14 languages, 300 FLEURS test clips each</summary>

| Language | Original Nano | 2x2 Nano | Change, 95% interval | Verdict |
|---|---:|---:|---:|---|
| Arabic | 11.1 | 11.3 | -0.4 to +0.6 | no clear change |
| Chinese | 9.2 | 9.6 | -0.1 to +0.8 | no clear change |
| Dutch | 5.6 | 6.0 | +0.1 to +0.8 | worse |
| English | 4.8 | 5.0 | -0.0 to +0.5 | no clear change |
| French | 4.8 | 4.9 | -0.3 to +0.5 | no clear change |
| German | 4.0 | 4.3 | -0.1 to +0.7 | no clear change |
| Greek | 8.0 | 8.5 | -0.0 to +0.9 | no clear change |
| Italian | 2.1 | 2.2 | -0.1 to +0.4 | no clear change |
| Japanese | 4.2 | 4.3 | -0.3 to +0.5 | no clear change |
| Korean | 5.1 | 4.9 | -0.4 to -0.0 | better |
| Polish | 6.1 | 6.8 | +0.1 to +1.3 | worse |
| Portuguese | 3.9 | 4.3 | +0.2 to +0.7 | worse |
| Spanish | 3.3 | 3.5 | -0.2 to +0.4 | no clear change |
| Vietnamese | 5.2 | 5.5 | +0.1 to +0.7 | worse |

On 200 Common Voice clips each, a harder and different kind of recording, the change is larger: Dutch 2.9 to 4.9, Vietnamese 8.6 to 11.6, Polish 6.8 to 7.9, Greek 14.2 to 14.9.

</details>

Word timestamps moved by 5 ms on average compared with the original, measured on 1,906 word boundaries in Cohere's own reference clips.

### Builds compared

| Build | Welsh | Swahili | Dutch | English | Polish | Greek | Speed | Memory |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Safetensors, fp32 | 24.0 | 15.3 | 6.0 | 6.4 | 5.6 | 8.0 | 20 to 29x | 3.4 GB |
| GGUF F16 | 24.2 | 14.9 | 6.0 | 6.4 | 5.6 | 8.0 | 31 to 49x | not measured |
| GGUF Q8_0 | 23.8 | 14.9 | 6.0 | 6.4 | 5.1 | 8.0 | 10 to 48x | not measured |
| MLX 8-bit | 24.4 | 16.1 | 6.2 | 6.4 | 5.6 | 8.2 | 31 to 52x | 3.9 GB |
| GGUF Q8_0, Windows, processor only | 24.2 | 14.4 | 6.0 | 6.4 | 5.6 | 8.0 | 8x | 0.8 GB |
| GGUF Q8_0, Linux, processor only | 24.0 | 14.9 | 6.0 | 6.4 | 5.6 | 8.2 | 9x | 0.9 GB |
| GGUF Q8_0, Linux, Tesla T4 | 23.8 | 14.9 | 6.0 | 6.4 | 5.6 | 8.0 | 118x | 0.7 GB |

Error rate in percent on 20 FLEURS clips per language, one clip at a time. Speed is seconds of audio per second of work. The first four rows are a MacBook Air M4; the processor-only rows are GitHub's free 4-core machines, and the Tesla T4 is from Kaggle. Mac speeds differed a lot between runs, so the table gives the range; Q8_0 fell to 10x in one run and was above 30x in the others. Treat GGUF and MLX as equally fast on a Mac. Memory is the peak of the process, without the memory on the T4 itself. macOS does not count all memory of the GGUF builds, so those are left out.

## Training

All weights were trained except the word-timing heads and the batch-norm statistics.

| | |
|---|---|
| Welsh | 24,395 clips from Common Voice 17 and 3,263 from FLEURS |
| Swahili | 102,438 clips from Common Voice 17 and 2,998 from FLEURS |
| Original languages | 15,243 clips from YODAS, transcribed by [Cohere Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) (2B), whose word probabilities were also a training target |
| Length | 14,293 steps, 4.8 hours on two T4 cards on Kaggle |
| Final weights | 70% trained, 30% original |

Speakers and sentences of the Common Voice test set were kept out of the training data. The version was chosen on validation clips only. My first selection rule kept the old languages within 3% of the original's errors, and it picked a blend that had lost most of its Welsh. I changed the rule before any trained model had seen the test clips.

One thing that may save you time: about 45% of Nano's weights are near 0.0024 in size and the rest near 0.15. With a single learning rate, Adam rewrites the small ones and the model forgets its languages, even while practising them. Giving the small weights 1/64 of the learning rate fixed that. See `optimizer_for` in [train.py](https://github.com/Gitguy268/cohere-transcribe-2x2-nano/blob/main/train.py).

### Run it again

```
pip install -r requirements.txt
python data.py DATA
python train.py label DATA LABELS
python train.py fit DATA LABELS RUN --audio 90 --hours 4.8
python evaluate.py pick RUN DATA EVAL
python evaluate.py shift EVAL/model EVAL
python evaluate.py run EVAL/model 2x2 DATA EVAL
```

Training needs two graphics cards with 16 GB each. [PROGRESS.md](PROGRESS.md) is the log, failed runs included.

## Licence

Apache License 2.0, like the original. The changes and the training data are listed in [NOTICE](https://github.com/Gitguy268/cohere-transcribe-2x2-nano/blob/main/NOTICE). FLEURS and YODAS are CC BY 4.0, Common Voice is CC0. Model architecture, original weights and tokenizer by Cohere and Cohere Labs.
