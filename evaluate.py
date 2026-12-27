"""Checks and scores.

  python evaluate.py refs MODEL                         Cohere's 28 reference clips (unmodified Nano must match)
  python evaluate.py model WEIGHTS OUT [--alpha A]      Nano folder with new weights, optionally blended with Nano
  python evaluate.py pick RUN DATA OUT                  best snapshot and blend on validation -> OUT/model
  python evaluate.py run MODEL TAG DATA OUT [--sets P]  score every set whose name starts with P (default test-,ood-)
  python evaluate.py shift MODEL OUT                    word-time shift against Nano on the 28 clips
  python evaluate.py report OUT                         metrics.json with intervals and the gate
"""
import json
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from common import pick_device, NANO, NANO_DIR, NANO_REV, NEW, OLD, download, errors, load, paired_interval, score, summary, transcribe

LIMITS = {"test-fleurs-cy": "rumble-2.3", "test-cv-cy": "rumble-2.3", "test-fleurs-sw": "rumble-2.1", "test-cv-sw": "rumble-2.2"}
MAX_SHIFT_MS = 20


def samples():
    import soundfile as sf
    nano = Path(download(NANO, NANO_REV, NANO_DIR))
    data = json.loads((nano / "tests" / "samples.json").read_text())
    for s in data["samples"]:
        x, rate = sf.read(next(nano.glob(f"tests/audio/*{Path(s['audio']).name}")), dtype="float32")
        assert rate == 16000
        yield s, x


def refs(path):
    import torch
    model, processor = load(path, pick_device(), torch.float32)
    same = total = 0
    for s, x in samples():
        for mode in ("verbatim", "clean"):
            got = transcribe(model, processor, [x], s["language"], mode)[0]
            want = s["outputs"][mode]["transcript"]
            same, total = same + (got == want), total + 1
            if got != want:
                print(s["audio"], mode, "\n  want", want, "\n  got ", got, flush=True)
    print(f"{same}/{total} transcripts identical to Cohere's reference", flush=True)
    return same, total


def cohere_names(new, old):
    """transformers saves with a 'model.' prefix, the tied output layer, and without the fixed mel filters."""
    new = {k.removeprefix("model."): v for k, v in new.items() if k != "proj_out.weight"}
    new |= {k: v for k, v in old.items() if k.startswith("preprocessor.")}
    assert set(old) == set(new), sorted(set(old) ^ set(new))[:9]
    return new


def build(weights, out, alpha=1.0):
    """Nano's folder (tokenizer, configs) with cy/sw enabled and the new weights: alpha * new + (1 - alpha) * Nano."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file
    nano, out = Path(download(NANO, NANO_REV, NANO_DIR)), Path(out)
    shutil.copytree(nano, out, dirs_exist_ok=True, ignore=shutil.ignore_patterns("model.safetensors", "tests", ".cache", "README.md", ".gitattributes"))
    old, new = load_file(nano / "model.safetensors"), load_file(weights)
    new = cohere_names(new, old)
    assert all(old[k].shape == new[k].shape for k in old)
    # Never trained, so they must be untouched: the timing heads and the batch-norm statistics.
    fixed = [k for k in old if k.startswith("aux_ctc.") or "running_" in k]
    assert fixed and all(torch.equal(old[k], new[k].to(old[k].dtype)) for k in fixed)
    merged = {k: (new[k] if alpha == 1 else (1 - alpha) * old[k].double() + alpha * new[k].double()).to(old[k].dtype).contiguous() for k in old}
    with safe_open(nano / "model.safetensors", "pt") as f:
        save_file(merged, out / "model.safetensors", metadata=f.metadata() or {"format": "pt"})
    print("built", out, "alpha", alpha, flush=True)


def run(path, tag, data, out, prefixes=("test-", "ood-")):
    import torch
    from train import arrow, rows_at
    table = arrow(Path(data) / "eval.arrow")
    picked = [i for i, s in enumerate(table["source"].to_pylist()) if s.startswith(tuple(prefixes))]
    rows = [dict(r, reference=r["text"]) for r in rows_at(table, picked)]
    names = sorted({r["source"] for r in rows}, key=lambda n: -sum(r["seconds"] for r in rows if r["source"] == n))
    gpus = max(1, torch.cuda.device_count())
    cuda = torch.cuda.is_available()

    def work(gpu):
        model, processor = load(path, f"cuda:{gpu}" if cuda else pick_device())
        for name in names[gpu::gpus]:
            part = [r for r in rows if r["source"] == name]
            r = score(model, processor, part, part[0]["language"], Path(out) / f"{tag}-{name}.jsonl")
            print(tag, name, r, flush=True)

    with ThreadPoolExecutor(gpus) as pool:
        list(pool.map(work, range(gpus)))


TARGET = {"fleurs-cy": 33.39, "cv-cy": 34.05, "fleurs-sw": 26.63, "cv-sw": 42.56}  # Rumble's best scores, see README
MARGIN = 3.0


def choose(options):
    """Fewest old-language errors among the options that beat all four targets with MARGIN to spare on validation.
    The first rule (old languages within 3% of Nano) picked the 0.5 blend, which had lost Welsh; changed before any
    trained model had seen the test set."""
    good = [o for o in options if all(o["new"][n] <= t - MARGIN for n, t in TARGET.items())]
    return min(good or options, key=lambda o: (o["guard"], sum(o["new"].values())))


def pick(run_dir, data, out):
    out, options = Path(out), []
    for snap in sorted(Path(run_dir).glob("weights-*"))[-2:]:
        for alpha in (1.0, 0.75, 0.7, 0.65, 0.6, 0.5):
            tag, folder = f"{snap.name}-{alpha}", Path("/tmp/try")
            if len(list((out / "val").glob(f"{tag}-val-*.jsonl"))) < len(NEW) * 2 + len(OLD):
                shutil.rmtree(folder, ignore_errors=True)
                build(snap / "model.safetensors", folder, alpha)
                run(folder, tag, data, out / "val", ["val-"])
            logs = {f.stem.removeprefix(tag + "-val-"): summary(read(f)) for f in (out / "val").glob(f"{tag}-val-*.jsonl")}
            options.append(dict(snap=str(snap), alpha=alpha, new={n: round(logs[n]["wer"], 2) for n in TARGET},
                                guard=sum(logs[f"fleurs-{c}"]["errors"] for c in OLD.values())))
            print(options[-1], flush=True)
    best = choose(options)
    print("chosen", best, flush=True)
    (out / "pick.json").write_text(json.dumps(dict(options=options, chosen=best), indent=2))
    build(Path(best["snap"]) / "model.safetensors", out / "model", best["alpha"])


def shift(path, out):
    """Both models time the same reference transcript, so every word has a partner."""
    import numpy as np
    import torch
    dev = pick_device()
    pair, gaps = [load(p, dev, torch.float32) for p in (NANO_DIR, path)], []
    for s, x in samples():
        times = []
        for model, processor in pair:
            b = processor.apply_transcription_request([x], language=s["language"]).to(dev)
            with torch.inference_mode():
                enc = model.model.encoder(b["input_features"], attention_mask=b["attention_mask"], output_hidden_states=True)
                logits = model.get_alignment_logits(enc, b["input_features"], b["attention_mask"])
            got = processor.align_word_timestamps(s["outputs"]["verbatim"]["transcript"], logits, b["attention_mask"],
                                                  language=s["language"], audio_chunk_index=b["audio_chunk_index"])
            got = got[0] if isinstance(got, list) else got
            times.append([w["timestamp"] for w in got["chunks"]])
        if len(times[0]) != len(times[1]):
            print("different word count", s["audio"], len(times[0]), len(times[1]), flush=True)
            continue
        gaps += [abs(a - b) * 1000 for one, two in zip(*times) for a, b in zip(one, two)]
    result = dict(boundaries=len(gaps), mean_ms=float(np.mean(gaps)), median_ms=float(np.median(gaps)), p95_ms=float(np.percentile(gaps, 95)))
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / "shift.json").write_text(json.dumps(result, indent=2))
    print("word-time shift", result, flush=True)


def read(path):
    return [json.loads(line) for line in Path(path).open()]


def gate(report, shift_ms):
    fails = []
    for name, rival in LIMITS.items():
        r = report[name]
        if r["2x2"]["wer"] >= r[rival]["wer"]:
            fails.append(f"{name}: not better than {rival}")
    for code in OLD.values():
        if report[f"test-fleurs-{code}"]["vs_nano"][0] > 0:
            fails.append(f"test-fleurs-{code}: worse than Nano (95% interval above 0)")
    if shift_ms > MAX_SHIFT_MS:
        fails.append(f"word times moved {shift_ms:.0f} ms on average")
    return dict(passed=not fails, failures=fails)


def report(out):
    from huggingface_hub import hf_hub_download
    out, rep = Path(out), {}
    for f in sorted(out.glob("2x2-*.jsonl")):
        name = f.stem.removeprefix("2x2-")
        mine, nano = read(f), read(out / f"nano-{name}.jsonl")
        rep[name] = {"2x2": summary(mine), "nano": summary(nano), "vs_nano": paired_interval(nano, mine)}
        if name in LIMITS:
            place = {"test-fleurs-cy": "cy_gb", "test-fleurs-sw": "sw_ke"}.get(name, name.removeprefix("test-"))
            for v in ("2.1", "2.2", "2.3"):
                log = read(hf_hub_download(f"Lucasgitguy-co/Rumble-{'2.3' if v == '2.1' else v}", f"eval/rumble-{v}-{place}.jsonl"))
                # Rescored with this repo's errors(): must equal the published counts, or the comparison is not fair.
                assert [errors(r["reference"], r["hypothesis"], name[-2:]) for r in log] == [(r["errors"], r["words"]) for r in log]
                rep[name][f"rumble-{v}"] = summary(log)
                rep[name][f"vs_rumble-{v}"] = paired_interval(log, mine)
    moved = json.loads((out / "shift.json").read_text())
    result = dict(sets=rep, shift=moved, gate=gate(rep, moved["mean_ms"]))
    (out / "metrics.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result["gate"], indent=2), flush=True)


if __name__ == "__main__":
    mode, args = sys.argv[1], sys.argv[2:]
    extra = {args[i][2:]: args[i + 1] for i in range(len(args)) if args[i].startswith("--")}
    plain = args[:next((i for i, x in enumerate(args) if x.startswith("--")), len(args))]
    if mode == "refs":
        same, total = refs(download(NANO, NANO_REV, NANO_DIR) if plain[0] == "nano" else plain[0])
    elif mode == "model":
        build(*plain, alpha=float(extra.get("alpha", 1)))
    elif mode == "run":
        run(*plain, prefixes=extra.get("sets", "test-,ood-").split(","))
    else:
        {"shift": shift, "report": report, "pick": pick}[mode](*plain)
