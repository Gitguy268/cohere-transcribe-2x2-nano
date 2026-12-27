"""Score one build on 20 FLEURS test clips in each of 6 languages: python check_formats.py KIND MODEL DATA [OUT.json]
KIND is hf, mlx, gguf, or gguf-cpu / gguf-cuda to force one device; MODEL is a path, or for gguf a file in the HF repo.
Every engine gets one clip at a time and the language code. Speed = seconds of audio per second, after one warm-up clip."""
import json
import random
import sys
import time
from pathlib import Path

import pyarrow as pa

from common import SEED, errors, wave

LANGS, CLIPS = ("cy", "sw", "nl", "en", "pl", "el"), 20


def engine(kind, path):
    if kind == "mlx":
        import mac_transcribe  # noqa: F401  (adds cy and sw)
        from mlx_audio.stt import load
        model = load(path)
        return lambda x, code: model.generate(x, language=code).text
    if kind.startswith("gguf"):
        import transcribe_cpp
        if not Path(path).exists():
            from huggingface_hub import hf_hub_download
            path = hf_hub_download("Lucasgitguy-co/cohere-transcribe-2x2-nano-GGUF", path)
        session = transcribe_cpp.Model(path, backend=kind.partition("-")[2] or "auto").session()
        return lambda x, code: session.run(x, language=code).text
    import torch
    from common import load, pick_device, transcribe
    pair = load(path, pick_device(), torch.float32)
    return lambda x, code: transcribe(*pair, [x], code)[0]


def peak_gb():
    if sys.platform == "win32":
        import psutil
        return psutil.Process().memory_info().peak_wset / 2**30
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**30 if sys.platform == "darwin" else 2**20)


def main(kind, path, data, out=None):
    table = pa.ipc.open_file(pa.memory_map(str(Path(data) / "eval.arrow"))).read_all()
    source = table["source"].to_pylist()
    run, result, audio, spent = engine(kind, path), {}, 0, 0
    for code in LANGS:
        rows = [i for i, s in enumerate(source) if s == f"test-fleurs-{code}"]
        if not rows:
            continue
        rows = [table.slice(i, 1).to_pylist()[0] for i in random.Random(SEED).sample(rows, min(CLIPS, len(rows)))]
        if not result:
            run(wave(rows[0]["audio"]), code)
        total = words = 0
        for r in rows:
            x = wave(r["audio"])
            t = time.perf_counter()
            text = run(x, code)
            spent, audio = spent + time.perf_counter() - t, audio + len(x) / 16000
            e, n = errors(r["text"], text, code)
            total, words = total + e, words + n
        result[code] = round(100 * total / words, 2)
    result = dict(engine=kind, model=Path(path).name, wer=result, speed=round(audio / spent, 1),
                  peak_gb=round(peak_gb(), 2))
    print(json.dumps(result), flush=True)
    if out:
        Path(out).write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:])
