"""Build the three data files (CPU only): python data.py OUT [--small]

  new.arrow    Welsh + Swahili training clips: Common Voice 17 validated + FLEURS train
  old.arrow    unlabelled YODAS clips of the 14 old languages, with the uploader's caption (train.py labels them)
  eval.arrow   the exact test clips of Rumble's published logs, validation clips, and out-of-domain controls
"""
import json
import random
import shutil
import sys
import tarfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

from common import (CV, CV_REV, FLEURS, FLEURS_REV, NEW, OLD, SEED, YODAS, YODAS_REV, flac, norm, wave)

TMP = Path("/tmp/dl")
SCHEMA = pa.schema([("audio", pa.binary()), ("text", pa.string()), ("language", pa.string()),
                    ("source", pa.string()), ("path", pa.string()), ("seconds", pa.float32())])
SW_CAP, YODAS_CLIPS = 80_000, 1800  # about 160,000 Swahili clips pass the filter
MAX_S, MIN_S = 30.0, 1.0  # the model trains on 30 s at most
MAX_CHUNK, MIN_CHUNK, MAX_GAP = 20.0, 3.0, 1.0


def key(sentence):
    return " ".join(norm(sentence))


def convert(job):
    data, text, language, source, path = job
    try:
        x = wave(data)
    except Exception as e:  # a broken upload: count it, do not stop a two-hour job
        return ("bad", f"{path}: {e}")
    seconds = len(x) / 16000
    evaluation = source.startswith(("test-", "val-", "ood-"))  # never drop a test clip
    if not evaluation and (not (MIN_S <= seconds <= MAX_S) or not text.strip()):
        return ("length", path)
    return dict(audio=flac(x), text=text.strip(), language=language, source=source, path=path, seconds=seconds)


class Writer:
    def __init__(self, path, pool):
        self.sink = pa.OSFile(str(path), "wb")
        self.out, self.pool, self.counts = pa.ipc.new_file(self.sink, SCHEMA), pool, {}

    def add(self, jobs):
        rows = []
        for r in self.pool.map(convert, jobs, chunksize=16):
            k = r[0] if isinstance(r, tuple) else f"{r['language']}/{r['source']}"
            self.counts[k] = self.counts.get(k, 0) + 1
            if isinstance(r, dict):
                rows.append(r)
        if rows:
            self.out.write_batch(pa.RecordBatch.from_pylist(rows, schema=SCHEMA))

    def close(self):
        self.out.close()
        self.sink.close()
        return self.counts


def fetch(repo, rev, name):
    return hf_hub_download(repo, name, repo_type="dataset", revision=rev, local_dir=TMP)


def table(repo, rev, name, columns):
    """Yield row-group tables of one parquet file, then delete the download."""
    path = Path(fetch(repo, rev, name))
    f = pq.ParquetFile(path)
    for g in range(f.num_row_groups):
        yield f.read_row_group(g, columns=columns)
    path.unlink()


def held_out(rows):
    """Speakers and sentences that training may not contain: all of test, and the validation clips in use."""
    return {r["client_id"] for r in rows}, {key(r["sentence"]) for r in rows}


def allowed(client, sentence, held):
    return client not in held[0] and key(sentence) not in held[1]


def cv_files(code, split):
    return [f for f in CV_FILES if f.startswith(f"{code}/{split}/")]


def cv_eval_rows(code, split):
    rows = []
    for f in cv_files(code, split):
        for t in table(CV, CV_REV, f, ["client_id", "path", "audio", "sentence"]):
            rows += t.to_pylist()
    return rows


def fleurs_rows(locale, split):
    rows = []
    for t in table(FLEURS, FLEURS_REV, f"{locale}/{split}/0000.parquet", ["path", "audio", "raw_transcription"]):
        rows += t.to_pylist()
    return rows


def rumble_log(name):
    repo = "Lucasgitguy-co/Rumble-2.3"
    path = hf_hub_download(repo, f"eval/rumble-2.3-{name}.jsonl", local_dir=TMP / "rumble")
    return {json.loads(line)["path"]: json.loads(line)["reference"] for line in open(path)}


def spans(text):
    """Merge neighbouring subtitle lines of one video into 3-20 s spans; ids end in -start-end (centiseconds)."""
    out, cur = [], None
    for utt, line in sorted(text.items()):
        start, end = (int(x) / 100 for x in utt.rsplit("-", 2)[1:])
        if cur and start - cur[1] <= MAX_GAP and end - cur[0] <= MAX_CHUNK:
            cur = (cur[0], end, cur[2] + " " + line)
        else:
            if cur:
                out.append(cur)
            cur = (start, end, line)
    if cur:
        out.append(cur)
    return [s for s in out if MIN_CHUNK <= s[1] - s[0] <= MAX_CHUNK]


def yodas(code, limit):
    count, rng = 0, np.random.default_rng(SEED)
    for shard in range(3):
        tar = Path(fetch(YODAS, YODAS_REV, f"data/{code}000/audio/{shard:08d}.tar.gz"))
        text = Path(fetch(YODAS, YODAS_REV, f"data/{code}000/text/{shard:08d}.json"))
        texts = {v["audio_id"]: v["text"] for v in json.loads(text.read_text())}
        with tarfile.open(tar) as t:
            for member in t:
                video = Path(member.name).stem
                if not member.isfile() or video not in texts:
                    continue
                x = wave(t.extractfile(member).read())
                cut = spans(texts[video])
                jobs = []
                for i in rng.permutation(len(cut))[:30]:  # few clips per video: more speakers
                    a, b, line = cut[i]
                    jobs.append((flac(x[int(a * 16000):int(b * 16000)]), line, code, "yodas", f"{video}-{int(a * 100):08d}"))
                count += len(jobs)
                yield jobs
                if count >= limit:
                    break
        tar.unlink()
        if count >= limit:
            return


def main(out, small=False):
    global CV_FILES
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    CV_FILES = sorted(f for f in HfApi().list_repo_files(CV, repo_type="dataset", revision=CV_REV) if f.endswith(".parquet"))
    pool, counts = ProcessPoolExecutor(), {}

    ev, held = Writer(out / "eval.arrow", pool), {}
    for locale, code in (NEW | OLD).items():
        if small and code not in ("cy", "sw", "nl"):
            continue
        want = rumble_log(locale)
        rows = [r for r in fleurs_rows(locale, "test") if Path(r["path"]).name in want]
        assert len(rows) == len(want), (locale, len(rows), len(want))
        ev.add([(r["audio"]["bytes"], r["raw_transcription"], code, f"test-fleurs-{code}", Path(r["path"]).name) for r in rows])
        rows = fleurs_rows(locale, "validation")
        random.Random(f"{SEED}-{locale}").shuffle(rows)
        n = 150 if code in NEW.values() else 24
        ev.add([(r["audio"]["bytes"], r["raw_transcription"], code, f"val-fleurs-{code}", Path(r["path"]).name) for r in rows[:n]])
    for code in ("cy", "sw"):
        test, val = cv_eval_rows(code, "test"), cv_eval_rows(code, "validation")
        want = rumble_log(f"cv-{code}")
        rows = [r for r in test if Path(r["path"]).name in want]
        assert len(rows) == len(want), (code, len(rows), len(want))
        ev.add([(r["audio"]["bytes"], r["sentence"], code, f"test-cv-{code}", Path(r["path"]).name) for r in rows])
        random.Random(SEED).shuffle(val)
        held[code] = held_out(test + val[:150])  # Welsh repeats sentences: holding out all of validation leaves little
        ev.add([(r["audio"]["bytes"], r["sentence"], code, f"val-cv-{code}", Path(r["path"]).name) for r in val[:150]])
    for code in ("nl", "pl", "el", "vi"):  # old languages outside FLEURS and YODAS
        rows = cv_eval_rows(code, "test")
        random.Random(SEED).shuffle(rows)
        ev.add([(r["audio"]["bytes"], r["sentence"], code, f"ood-cv-{code}", Path(r["path"]).name) for r in rows[:200]])
    counts["eval"] = ev.close()
    print(counts, flush=True)

    new = Writer(out / "new.arrow", pool)
    for locale, code in NEW.items():
        new.add([(r["audio"]["bytes"], r["raw_transcription"], code, "fleurs", Path(r["path"]).name)
                 for r in fleurs_rows(locale, "train")])
        files = cv_files(code, "validated")
        files = files[:2] if small else files
        share, rng = min(1.0, SW_CAP / 160_000) if code == "sw" else 1.0, random.Random(SEED)
        for i, f in enumerate(files):
            for t in table(CV, CV_REV, f, ["client_id", "path", "audio", "sentence"]):
                new.add([(r["audio"]["bytes"], r["sentence"], code, "cv", r["path"]) for r in t.to_pylist()
                         if allowed(r["client_id"], r["sentence"], held[code]) and rng.random() < share])
            if i % 10 == 0:
                print(code, i, "/", len(files), new.counts, flush=True)
    counts["new"] = new.close()

    old = Writer(out / "old.arrow", pool)
    for code in (["nl"] if small else OLD.values()):
        for jobs in yodas(code, 100 if small else YODAS_CLIPS):
            old.add(jobs)
        print(code, old.counts, flush=True)
    counts["old"] = old.close()
    (out / "counts.json").write_text(json.dumps(counts, indent=2))
    shutil.rmtree(TMP, ignore_errors=True)
    print(json.dumps(counts, indent=2), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], "--small" in sys.argv)
