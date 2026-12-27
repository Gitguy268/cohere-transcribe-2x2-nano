"""Shared pieces: pins, text normalisation and scoring (same rules as Rumble), model loading, transcription."""
import io
import json
import os
import threading
import unicodedata
from pathlib import Path

import numpy as np
import soundfile as sf

NANO, NANO_REV = "CohereLabs/cohere-transcribe-2.0-nano", "5c711e69110b7a9759876fe2e1ad4d831ab7bdc8"
BIG, BIG_REV = "CohereLabs/cohere-transcribe-2.0", "48365bd792a8542f8a833ee468c261106a9dc80d"
FLEURS, FLEURS_REV = "google/fleurs", "d5f215a493cfee7cb1c6cf53fca907904cd02f61"
CV, CV_REV = "fixie-ai/common_voice_17_0", "34f78a43893414e7b6e271ba94c1d5e05f18b239"
YODAS, YODAS_REV = "espnet/yodas2.1", "1b8ee741784192802c676d3a168eb5f6bbda5059"
SEED = 2101  # Rumble's seed
NEW = {"cy_gb": "cy", "sw_ke": "sw"}
OLD = {"ar_eg": "ar", "de_de": "de", "el_gr": "el", "en_us": "en", "es_419": "es", "fr_fr": "fr", "it_it": "it",
       "ja_jp": "ja", "ko_kr": "ko", "nl_nl": "nl", "pl_pl": "pl", "pt_br": "pt", "vi_vn": "vi", "cmn_hans_cn": "zh"}
CHARS = {"ja", "ko", "zh"}  # scored by character
RATE = 16000
LOADING = threading.Lock()
NANO_DIR = os.environ.get("NANO_DIR", "/tmp/nano")


def norm(text):
    text = unicodedata.normalize("NFC", text).casefold().replace("’", "'")
    return "".join(" " if unicodedata.category(c).startswith("P") and c != "'" else c for c in text).split()


def tokens(text, chars=False):
    words = norm(text)
    return list("".join(words)) if chars else words


def errors(reference, hypothesis, code):
    from rapidfuzz.distance import Levenshtein
    ref = tokens(reference, code in CHARS)
    return Levenshtein.distance(ref, tokens(hypothesis, code in CHARS)), len(ref)


def wave(data):
    x, rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    x = x.mean(1)
    if rate != RATE:
        import soxr
        x = soxr.resample(x, rate, RATE, quality="HQ")
    return x


def flac(x):
    buf = io.BytesIO()
    sf.write(buf, np.clip(x, -1, 1), RATE, format="FLAC")
    return buf.getvalue()


def paired_interval(a, b, seed=SEED):
    """95% bootstrap interval of the corpus error-rate change b - a, in points, resampling clips."""
    b = {r["path"]: r for r in b}
    assert set(b) == {r["path"] for r in a}, "logs must cover the same clips"
    b = [b[r["path"]] for r in a]
    ea, eb, w = (np.array([r[k] for r in rows]) for rows, k in ((a, "errors"), (b, "errors"), (a, "words")))
    idx = np.random.default_rng(seed).integers(0, len(w), (2000, len(w)))
    deltas = 100 * (eb[idx].sum(1) - ea[idx].sum(1)) / w[idx].sum(1)
    return [float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))]


def add_languages(folder):
    """Let the saved processor accept cy and sw. The tokens <|cy|> and <|sw|> are already in Cohere's vocabulary."""
    folder = Path(folder)
    template = folder / "chat_template.jinja"
    text = template.read_text()
    if "'cy'" not in text:
        new = text.replace("['ar', 'de',", "['ar', 'cy', 'de',", 1).replace("'pt', 'vi',", "'pt', 'sw', 'vi',", 1)
        assert "'cy'" in new and "'sw'" in new, "chat template layout changed"
        template.write_text(new)
    config = folder / "processor_config.json"
    data = json.loads(config.read_text())
    slots = data.get("prompt_slots", {}).get("language")
    if slots:
        slots["values"] = sorted({*slots["values"], *NEW.values()})
        config.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def download(repo, rev, dest):
    from huggingface_hub import snapshot_download
    snapshot_download(repo, revision=rev, local_dir=dest, ignore_patterns=["assets/*", "fp8*"])
    add_languages(dest)
    return dest


def pick_device():
    import torch
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def load(path, device, dtype=None):
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
    with LOADING:  # from_pretrained changes global state, and two threads may load at once
        model = AutoModelForSpeechSeq2Seq.from_pretrained(path, dtype=dtype or torch.float16).to(device).eval()
        return model, AutoProcessor.from_pretrained(path)


def transcribe(model, processor, waves, language, mode="verbatim"):
    """processor.decode() refuses chunked cy/sw audio (its language list is fixed in transformers), so join here."""
    import torch
    inputs = processor.apply_transcription_request(waves, language=language, transcript_mode=mode)
    chunks = inputs["audio_chunk_index"]
    with torch.inference_mode():
        out = model.generate(**inputs.to(model.device, dtype=model.dtype))
    texts = [t.strip() for t in processor.tokenizer.batch_decode(out, skip_special_tokens=True)]
    return processor._reassemble_chunk_texts(texts, chunks, "" if language in ("ja", "zh") else " ")


def score(model, processor, rows, code, log=None, seconds=240):
    """rows: dicts with path, audio (encoded bytes), reference. Returns WER (CER for ja/ko/zh); one log line per clip."""
    if log and Path(log).exists():
        done = [json.loads(line) for line in Path(log).open()]
        if {d["path"] for d in done} == {r["path"] for r in rows}:
            return summary(done)
    clips = sorted(((r, wave(r["audio"])) for r in rows), key=lambda c: len(c[1]))
    out, batch = [], []

    def flush():
        for (r, _), text in zip(batch, transcribe(model, processor, [w for _, w in batch], code), strict=True):
            e, n = errors(r["reference"], text, code)
            out.append(dict(path=r["path"], reference=r["reference"], hypothesis=text, errors=e, words=n))
        batch.clear()

    for clip in clips:  # sorted, so the newest clip is the longest of the batch
        if batch and (len(batch) + 1) * len(clip[1]) > seconds * RATE:
            flush()
        batch.append(clip)
    flush()
    if log:
        Path(log).parent.mkdir(parents=True, exist_ok=True)
        Path(log).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out))
    return summary(out)


def summary(log):
    e, w = sum(r["errors"] for r in log), sum(r["words"] for r in log)
    return dict(clips=len(log), errors=e, words=w, wer=100 * e / w)
