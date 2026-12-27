"""Teach Nano Welsh and Swahili; the 2B model and a frozen copy of Nano hold the 14 old languages and the word timing.

  python train.py label DATA OUT                        2B transcripts of old.arrow -> OUT/old_labels.json
  python train.py bench DATA LABELS                     speed and memory for a few batch sizes
  python train.py fit DATA LABELS OUT --hours H [--total STEPS] [--resume CKPT] [--every N] [--audio SECONDS]

Two GPUs: the student trains on cuda:0, both frozen models run on cuda:1.
"""
import argparse
import json
import os
import random
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import torch
import torch.nn.functional as F

from common import (BIG, BIG_REV, CHARS, NANO, NANO_DIR, NANO_REV, NEW, OLD, RATE, SEED, download, errors, load, score, tokens,
                    transcribe, wave)

LR, WARMUP, OLD_SHARE, FLEURS_REPEAT = 1e-4, 500, 0.3, 3
KD, ALIGN = 1.0, 0.2
FIRST = 1500  # an early check, so that a bad run ends after half an hour
SMALL = 1 / 64  # LR factor for the small-scale weights, see optimizer_for
CAPTION = 0.35  # keep an old-language clip if the 2B transcript differs at most this much from the caption


KIND = "cuda" if torch.cuda.is_available() else "mps"
STUDENT = "cuda:0" if KIND == "cuda" else "mps"
FROZEN = "cuda:1" if torch.cuda.device_count() > 1 else STUDENT
if os.environ.get("TINY_TEACHER"):  # path test on a small machine: Nano plays the 2B model
    BIG, BIG_REV = NANO, NANO_REV


def arrow(path):
    return pa.ipc.open_file(pa.memory_map(str(path))).read_all()


def rows_at(table, indices):
    """table.take() overflows once a binary column passes 2 GB, so read row by row (no copy of the rest)."""
    return [table.slice(i, 1).to_pylist()[0] for i in indices]


def label(data, out):
    table = arrow(Path(data) / "old.arrow")
    big = download(BIG, BIG_REV, "/tmp/big")
    meta = table.select(["language", "seconds"]).to_pydict()
    order = sorted(range(table.num_rows), key=lambda i: (meta["language"][i], meta["seconds"][i]))
    batches = []
    for i in order:
        last = batches[-1] if batches else None
        if last and meta["language"][last[0]] == meta["language"][i] and (len(last) + 1) * meta["seconds"][i] <= 200:
            last.append(i)
        else:
            batches.append([i])

    gpus = sorted({STUDENT, FROZEN})

    def work(gpu):
        model, processor = load(big, gpu)
        done = {}
        for n, batch in enumerate(batches[gpus.index(gpu)::len(gpus)]):
            rows, code = rows_at(table, batch), meta["language"][batch[0]]
            for r, text in zip(rows, transcribe(model, processor, [wave(r["audio"]) for r in rows], code), strict=True):
                e, words = errors(r["text"], text, code)
                enough = len(tokens(text, code in CHARS)) >= (8 if code in CHARS else 3)
                done[r["path"]] = dict(language=code, text=text, keep=bool(enough and words and e / words <= CAPTION))
            if n % 100 == 0:
                print(gpu, n, "/", len(batches) // len(gpus), flush=True)
        return done

    labels = {}
    with ThreadPoolExecutor() as pool:
        for part in pool.map(work, gpus):
            labels |= part
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / "old_labels.json").write_text(json.dumps(labels, ensure_ascii=False))
    kept = {c: sum(v["keep"] for v in labels.values() if v["language"] == c) for c in OLD.values()}
    print("kept", kept, "of", table.num_rows, flush=True)


def epoch_batches(new, old, epoch, audio_s, share=OLD_SHARE):
    """new, old: lists of (seconds, repeat). Returns batches of (is_old, row), similar lengths together.
    The order depends only on the epoch, so a resumed run continues exactly where it stopped."""
    rng = random.Random(f"{SEED}-{epoch}")
    refs = [(0, i) for i, (_, repeat) in enumerate(new) for _ in range(repeat)]
    seconds = sum(new[i][0] for _, i in refs)
    want, order = seconds * share / (1 - share), list(range(len(old)))
    while want > 0 and order:
        rng.shuffle(order)
        for i in order:
            refs.append((1, i))
            want -= old[i][0]
            if want <= 0:
                break
    rng.shuffle(refs)
    length = lambda ref: (old if ref[0] else new)[ref[1]][0]
    batches = []
    for start in range(0, len(refs), 2000):
        batch = []
        for ref in sorted(refs[start:start + 2000], key=length):
            if batch and (len(batch) + 1) * length(ref) > audio_s:
                batches.append(batch)
                batch = []
            batch.append(ref)
        batches.append(batch)
    rng.shuffle(batches)
    return batches


def balance(seconds, source, language):
    """(seconds, repeat) per clip: FLEURS counts three times, then the smaller language is repeated to match."""
    repeat = [FLEURS_REPEAT if s == "fleurs" else 1 for s in source]
    total = {c: sum(s * r for s, r, x in zip(seconds, repeat, language) if x == c) for c in NEW.values()}
    return [(s, r * max(1, round(max(total.values()) / max(total[x], 1)))) for s, r, x in zip(seconds, repeat, language)]


def augment(x, rng):
    import soxr
    if rng.random() < 0.5:  # speed and pitch together, up to 10%
        x = soxr.resample(x, RATE, int(RATE * rng.uniform(0.9, 1.1)))
    if rng.random() < 0.3:
        level = np.sqrt((x ** 2).mean() + 1e-9) * 10 ** (-rng.uniform(10, 30) / 20)
        x = x + level * np.random.default_rng(rng.getrandbits(32)).standard_normal(len(x))
    return (x * rng.uniform(0.6, 1.1)).clip(-1, 1).astype(np.float32)


def prompt(language, rng):
    """Mostly the named language; sometimes auto-detect, and sometimes clean mode (read speech has no fillers)."""
    code = "unklang" if rng.random() < 0.2 else language
    mode = "clean" if rng.random() < 0.2 else "verbatim"
    return f"<|startofcontext|><|startoftranscript|><|pnc|><|{mode}|><|{code}|>"


class Batches(torch.utils.data.Dataset):
    def __init__(self, data, labels, processor, audio_s, epoch=0, start=0, share=None):
        self.tables = [arrow(Path(data) / "new.arrow"), arrow(Path(data) / "old.arrow")]
        marks = json.loads((Path(labels) / "old_labels.json").read_text())
        paths = self.tables[1]["path"].to_pylist()
        self.kept = [i for i, p in enumerate(paths) if marks[p]["keep"]]
        self.labels = [marks[paths[i]]["text"] for i in self.kept]
        new = balance(*(self.tables[0][c].to_pylist() for c in ("seconds", "source", "language")))
        seconds = self.tables[1]["seconds"].to_pylist()
        self.sizes = new, [(seconds[i], 1) for i in self.kept]
        self.processor, self.audio_s, self.epoch = processor, audio_s, epoch
        self.batches = epoch_batches(*self.sizes, epoch, audio_s, share or OLD_SHARE)[start:]
        self.start = start

    def __len__(self):
        return len(self.batches)

    def __getitem__(self, n):
        rng = random.Random(f"{SEED}-{self.epoch}-{self.start + n}")
        waves, texts, old = [], [], []
        for is_old, i in self.batches[n]:
            r = rows_at(self.tables[is_old], [self.kept[i] if is_old else i])[0]
            x = wave(r["audio"])
            waves.append(x if is_old else augment(x, rng)[:30 * RATE])
            texts.append(prompt(r["language"], rng) + (self.labels[i] if is_old else r["text"]) + "<|endoftext|>")
            old.append(bool(is_old))
        b = self.processor(audio=waves, text=texts, sampling_rate=RATE, output_labels=True)
        out = {k: b[k] for k in ("input_features", "attention_mask", "decoder_input_ids", "labels")}
        out["old"] = torch.tensor(old)
        return out


def mask_features(x, frames, new):
    """SpecAugment on the Welsh and Swahili rows only: the old rows must match what the frozen models hear."""
    x = x.clone()
    for i in new.nonzero().flatten().tolist():
        for _ in range(2):
            w = random.randint(0, 20)
            f = random.randint(0, x.shape[2] - w)
            x[i, :, f:f + w] = 0
        n = int(frames[i])
        for _ in range(max(1, n // 300)):
            w = random.randint(0, min(40, n // 10))
            t = random.randint(0, max(0, n - w))
            x[i, t:t + w] = 0
    return x


def losses(model, frozen, batch, train=True):
    dev = torch.device(STUDENT)
    b = {k: v.to(dev, non_blocking=True) for k, v in batch.items()}
    x, mask, old = b["input_features"], b["attention_mask"], b["old"]
    seen = mask_features(x, mask.sum(1), ~old) if train else x
    with torch.autocast(KIND, dtype=torch.float16):
        out = model(input_features=seen, attention_mask=mask, decoder_input_ids=b["decoder_input_ids"],
                    use_cache=False, output_hidden_states=True)
    logits = out.logits.float()
    ce = F.cross_entropy(logits.flatten(0, 1), b["labels"].flatten(), ignore_index=-100)
    if not old.any():
        return ce, dict(ce=ce.item())
    big, nano = frozen
    far = lambda t: t[old].to(FROZEN, non_blocking=True)
    with torch.no_grad():
        fx, fm = far(x).to(big.dtype), far(mask)
        teacher = big(input_features=fx, attention_mask=fm, decoder_input_ids=far(b["decoder_input_ids"]),
                      use_cache=False).logits.float().log_softmax(-1).to(dev)
        enc = nano.model.encoder(fx.float(), attention_mask=fm, output_hidden_states=True)
        ref = nano.get_alignment_logits(enc, fx.float(), fm)
        ref_ctc, ref_edge = (t.float().to(dev) for t in (ref.word_timestamp_logits, ref.word_boundary_logits))
        frames = enc.attention_mask.bool().to(dev)
    use = b["labels"][old] != -100
    kd = F.kl_div(logits[old].log_softmax(-1)[use], teacher[use], reduction="batchmean", log_target=True)
    # Word timing: the frozen heads must read the same thing from the changed encoder.
    with torch.autocast(KIND, enabled=False):
        mine = model.alignment_head(tuple(h[old].float() for h in out.encoder_hidden_states), x[old].float(), mask[old])
    ctc = F.kl_div(mine.word_timestamp_logits.log_softmax(-1)[frames], ref_ctc.log_softmax(-1)[frames],
                   reduction="batchmean", log_target=True)
    target, on = ref_edge.sigmoid(), mask[old].bool()
    edge = (F.binary_cross_entropy_with_logits(mine.word_boundary_logits, target, reduction="none")
            - F.binary_cross_entropy_with_logits(ref_edge, target, reduction="none"))[on].mean()
    total = ce + KD * kd + ALIGN * (ctc + 10 * edge)
    return total, dict(ce=ce.item(), kd=kd.item(), ctc=ctc.item(), edge=edge.item())


def setup():
    nano, big = download(NANO, NANO_REV, NANO_DIR), download(BIG, BIG_REV, "/tmp/big")
    a, b = (json.loads((Path(p) / "processor_config.json").read_text())["feature_extractor"] for p in (nano, big))
    assert a == b, "the teacher must hear the same features"
    model, processor = load(nano, STUDENT, torch.float32)
    # Nano stays in fp32: the variances in its timing head could overflow fp16.
    frozen = tuple(load(p, FROZEN, d)[0].requires_grad_(False) for p, d in ((big, None), (nano, torch.float32)))
    model.alignment_head.requires_grad_(False)
    # The model stays in eval mode: it has no dropout, and its batch norms must keep Cohere's running statistics.
    return model, processor, frozen


def one_thread(_):
    torch.set_num_threads(1)


def loader(dataset, workers=4):
    return torch.utils.data.DataLoader(dataset, batch_size=None, num_workers=workers, prefetch_factor=6 if workers else None,
                                       pin_memory=KIND == "cuda", worker_init_fn=one_thread)


def optimizer_for(model):
    """Half of Nano's weights have an RMS near 0.0024, the rest near 0.15. Adam moves every weight by about LR per step,
    so one LR for both rewrites the small ones (embeddings, q/k, outputs) within a few hundred steps."""
    small, normal = [], []
    for p in model.parameters():
        if p.requires_grad:
            (small if p.ndim > 1 and p.detach().float().pow(2).mean().sqrt() < 0.02 else normal).append(p)
    assert small and normal
    groups = [dict(params=normal, scale=1.0), dict(params=small, scale=SMALL)]
    return torch.optim.AdamW(groups, lr=LR, betas=(0.9, 0.98), weight_decay=0.01)


def step_once(model, frozen, batch, opt, scaler):
    loss, parts = losses(model, frozen, batch)
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(opt)  # skipped by the scaler when a gradient overflowed
    scaler.update()
    return parts | dict(norm=float(norm))


def bench(data, labels):
    """Also writes the fastest batch size that leaves memory to spare; fit uses it unless --audio is given."""
    model, processor, frozen = setup()
    best = (0, 90)
    for audio_s in (90, 140, 200, 280):
        opt, scaler = optimizer_for(model), torch.amp.GradScaler(KIND, init_scale=1024)
        torch.cuda.reset_peak_memory_stats(0)
        ds = Batches(data, labels, processor, audio_s)
        try:
            sizes, t = 0, None
            for n, batch in enumerate(loader(ds)):
                if n == 5:
                    t = time.time()
                parts = step_once(model, frozen, batch, opt, scaler)
                assert all(np.isfinite(v) for k, v in parts.items() if k != "norm"), parts
                if n >= 5:
                    sizes += float(batch["attention_mask"].sum()) / 100
                if n == 45:
                    break
            spent = time.time() - t
            if torch.cuda.max_memory_allocated(0) < 12.5 * 2**30 and sizes / spent > best[0] * 1.03:
                best = (sizes / spent, audio_s)
            print(dict(audio_s=audio_s, epoch_steps=len(ds), steps_per_s=round((n - 4) / spent, 2), audio_x=round(sizes / spent),
                       peak0=round(torch.cuda.max_memory_allocated(0) / 2**30, 1),
                       peak1=round(torch.cuda.max_memory_allocated(1) / 2**30, 1), **parts), flush=True)
        except torch.OutOfMemoryError:
            print(audio_s, "out of memory", flush=True)
            break
        finally:
            opt = None
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
    (Path(labels) / "audio.json").write_text(json.dumps(best[1]))
    print("batch size:", best[1], "seconds of audio", flush=True)


def validate(model, processor, table, out, step):
    result = {}
    rows = rows_at(table, [i for i, s in enumerate(table["source"].to_pylist()) if s.startswith("val-")])
    with torch.autocast(KIND, dtype=torch.float16):
        for name in sorted({r["source"] for r in rows}):
            # shortcut: 50 of the 150 Welsh/Swahili clips, enough to see progress; evaluate.py pick uses all of them
            part = [dict(r, reference=r["text"]) for r in rows if r["source"] == name]
            part = part[::max(1, len(part) // 50)]
            result[name] = score(model, processor, part, part[0]["language"], out / "val" / f"{step}-{name}.jsonl")
    guard = sum(r["errors"] for n, r in result.items() if n.split("-")[-1] not in NEW.values())
    line = dict(step=step, guard_errors=guard, **{n: round(r["wer"], 2) for n, r in result.items()})
    print("validation", json.dumps(line), flush=True)
    with (out / "history.jsonl").open("a") as f:
        f.write(json.dumps(line) + "\n")
    return guard


def collapsed(guard, start):
    """Too far gone to come back: at LR 5e-5 the old languages went from 441 errors to 15,192 and ate 8 GPU hours."""
    return start is not None and guard > 2 * start


def save(model, processor, opt, scaler, state, out):
    tmp = Path("/tmp/ckpt.pt")
    torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(), state=state), tmp)
    (out / "ckpt.pt").unlink(missing_ok=True)  # Kaggle keeps 20 GB: no room for two
    shutil.move(tmp, out / "ckpt.pt")


def snapshot(model, processor, out, step):
    """evaluate.py model turns this into a complete folder with Cohere's own tensor names."""
    weights = {k: v.detach().to(torch.bfloat16).cpu() for k, v in model.state_dict().items()}
    model.save_pretrained(out / f"weights-{step:06d}", state_dict=weights)


def fit(a):
    began, out = time.time(), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    random.seed(SEED)
    torch.manual_seed(SEED)
    model, processor, frozen = setup()
    opt, scaler = optimizer_for(model), torch.amp.GradScaler(KIND, init_scale=1024)
    state = dict(step=0, epoch=0, batch=0)
    if a.resume:
        ck = torch.load(a.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        state = ck["state"]
        del ck
        old = Path(a.resume).parent
        for f in [old / "history.jsonl", *old.glob("weights-*/model.safetensors")]:
            if f.exists() and not (out / f.relative_to(old)).exists():
                (out / f.relative_to(old)).parent.mkdir(exist_ok=True)
                shutil.copy(f, out / f.relative_to(old))
        print("resumed", state, flush=True)
    audio = a.audio or json.loads((Path(a.labels) / "audio.json").read_text())
    if not a.total:
        a.total = state.get("total") or 10**9  # sized below, once the speed is known
    sched = lambda s: (a.lr or LR) * min(1.0, (s + 1) / WARMUP) * max(0.02, 1 - s / a.total)
    val = arrow(Path(a.data) / "eval.arrow")
    if state["step"] == 0 and not a.quick:
        state["guard"] = validate(model, processor, val, out, 0)
    t, bad, skipped = time.time(), 0, 0
    while state["step"] < a.total:
        ds = Batches(a.data, a.labels, processor, audio, state["epoch"], state["batch"], a.old_share)
        print("epoch", state["epoch"], "batches left", len(ds), flush=True)
        for batch in loader(ds, a.workers):
            for g in opt.param_groups:
                g["lr"] = sched(state["step"]) * g["scale"]
            try:
                parts = step_once(model, frozen, batch, opt, scaler)
            except torch.OutOfMemoryError:
                skipped += 1
                if skipped > 50:
                    raise
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                parts = dict(norm=0.0)
            bad = 0 if np.isfinite(parts["norm"]) else bad + 1
            if bad > 20:
                raise RuntimeError("20 overflowing steps in a row")
            state["step"] += 1
            state["batch"] += 1
            if state["step"] % (5 if a.quick else 100) == 0:
                print(state["step"], f"{(5 if a.quick else 100) / (time.time() - t):.2f} it/s", {k: round(v, 3) for k, v in parts.items()}, flush=True)
                t = time.time()
            if state["step"] == 400 and a.total == 10**9:
                rate = 200 / (time.time() - t_rate)
                left = a.hours * 3600 - (time.time() - began)
                a.total = state["total"] = int(400 + 0.93 * left * rate)  # the rest is for validation and saving
                a.every = a.total // 5 + 1
                print(f"{rate:.2f} steps/s: {a.total} steps, {a.total / len(ds):.2f} epochs, skipped {skipped}", flush=True)
            if state["step"] == 200:
                t_rate = time.time()
            over = time.time() - began > a.hours * 3600 or state["step"] == a.stop
            if state["step"] % a.every == 0 or state["step"] == FIRST or over or state["step"] >= a.total:
                snapshot(model, processor, out, state["step"])
                if not a.quick and collapsed(validate(model, processor, val, out, state["step"]), state.get("guard")):
                    print("old languages collapsed: stopping", flush=True)
                    over = True
                save(model, processor, opt, scaler, state, out)
                t = time.time()
            if over or state["step"] >= a.total:
                print("stopped at", state, flush=True)
                return
        state["epoch"], state["batch"] = state["epoch"] + 1, 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["label", "bench", "fit"])
    p.add_argument("data")
    p.add_argument("labels")  # for label: the output folder
    p.add_argument("out", nargs="?")
    p.add_argument("--total", type=int, help="steps (default: what fits in --hours)")
    p.add_argument("--hours", type=float, default=10.5)
    p.add_argument("--resume")
    p.add_argument("--every", type=int, default=3000)
    p.add_argument("--audio", type=int, help="seconds per batch (default: what bench chose)")
    p.add_argument("--lr", type=float)
    p.add_argument("--old-share", type=float)
    p.add_argument("--stop", type=int, help="stop at this step, with the schedule of the full --total")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--quick", action="store_true", help="skip validation (path test)")
    a = p.parse_args()
    if a.mode == "label":
        label(a.data, a.labels)
    elif a.mode == "bench":
        bench(a.data, a.labels)
    else:
        fit(a)
