import torch
import io
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import common  # noqa: E402
import data  # noqa: E402
import evaluate  # noqa: E402
import train  # noqa: E402


def test_held_out_speakers_and_sentences():
    held = data.held_out([dict(client_id="a", sentence="Bore da, bawb!")])
    assert not data.allowed("a", "something else", held)      # speaker of a test clip
    assert not data.allowed("b", "bore da bawb", held)        # same sentence, other punctuation
    assert data.allowed("b", "Nos da", held)


def test_eval_clips_are_never_dropped():
    short = common.flac(np.zeros(8000, np.float32))
    assert isinstance(data.convert((short, "ie", "cy", "test-cv-cy", "x")), dict)
    assert data.convert((short, "ie", "cy", "cv", "x")) == ("length", "x")


def test_batches_repeat_exactly_on_resume():
    new, old = [(3.0 + i % 9, 1) for i in range(500)], [(5.0 + i % 7, 1) for i in range(60)]
    full = train.epoch_batches(new, old, 2, 60)
    assert full == train.epoch_batches(new, old, 2, 60) != train.epoch_batches(new, old, 3, 60)
    refs = [r for b in full for r in b]
    assert sorted(i for o, i in refs if not o) == list(range(500))
    share = sum(old[i][0] for o, i in refs if o) / sum((old if o else new)[i][0] for o, i in refs)
    assert abs(share - train.OLD_SHARE) < 0.02
    size = lambda b: len(b) * max((old if o else new)[i][0] for o, i in b)
    assert max(map(size, full)) <= 60


def test_interval_and_gate():
    a = [dict(path=str(i), errors=2, words=10) for i in range(50)]
    b = [dict(r, errors=1) for r in reversed(a)]
    lo, hi = common.paired_interval(a, b)
    assert lo == hi == -10
    r = {n: {"2x2": dict(wer=20), v: dict(wer=30)} for n, v in evaluate.LIMITS.items()}
    for code in common.OLD.values():
        r[f"test-fleurs-{code}"] = dict(vs_nano=[-0.1, 0.4])
    assert evaluate.gate(r, 5)["passed"]
    r["test-fleurs-nl"]["vs_nano"] = [0.1, 0.9]
    r["test-cv-sw"]["2x2"]["wer"] = 31
    assert len(evaluate.gate(r, 25)["failures"]) == 3


def test_scoring_matches_rumble_rules():
    assert common.errors("Mae’n braf, heddiw.", "mae'n braf heddiw", "cy") == (0, 3)
    assert common.errors("東京", "東京都", "ja") == (1, 2)


def test_languages_get_equal_time():
    out = train.balance([2.0] * 9, ["cv"] * 8 + ["fleurs"], ["sw"] * 6 + ["cy"] * 3)
    assert [r for _, r in out] == [1] * 6 + [1, 1, 3]
    out = train.balance([2.0] * 8, ["cv"] * 8, ["sw"] * 6 + ["cy"] * 2)
    assert [r for _, r in out] == [1] * 6 + [3, 3]


def test_choice_needs_the_targets_first():
    good = {n: v - 5 for n, v in evaluate.TARGET.items()}
    a, b, c = dict(new=good, guard=520), dict(new=good, guard=480), dict(new=good | {"cv-cy": 57}, guard=444)
    assert evaluate.choose([a, b, c]) is b
    assert evaluate.choose([c]) is c


def test_reading_from_a_table_over_2_gb():
    import pyarrow as pa
    block = pa.array([b"x" * 2**28, b"y"], pa.binary())
    table = pa.table({"audio": pa.chunked_array([block] * 10), "n": pa.chunked_array([pa.array([i, -i]) for i in range(10)])})
    assert table["audio"].nbytes > 2**31
    assert [(r["audio"], r["n"]) for r in train.rows_at(table, [19, 1])] == [(b"y", -9), (b"y", 0)]


def test_a_collapse_of_the_old_languages_stops_the_run():
    assert train.collapsed(8200, 441) and not train.collapsed(600, 441) and not train.collapsed(8200, None)


def test_old_share_is_respected():
    new, old = [(5.0, 1)] * 600, [(10.0, 1)] * 50
    refs = [r for b in train.epoch_batches(new, old, 0, 90, 0.4) for r in b]
    seconds = sum(10 for is_old, _ in refs if is_old)
    assert abs(seconds / (seconds + 3000) - 0.4) < 0.01


def test_small_weights_get_small_steps():
    model = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.Linear(8, 8))
    torch.nn.init.normal_(model[0].weight, std=0.0024)
    torch.nn.init.normal_(model[1].weight, std=0.15)
    normal, small = train.optimizer_for(model).param_groups
    assert [id(p) for p in small["params"]] == [id(model[0].weight)] and small["scale"] == 1 / 64
    assert len(normal["params"]) == 3  # biases start at any size and stay with the normal weights
