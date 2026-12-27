"""Which weights did the damage? swap.py NANO SNAPSHOT EVAL.arrow : puts one group back to Cohere's values and rescored."""
import sys, torch
sys.path.insert(0, ".")
from pathlib import Path
from safetensors.torch import load_file
import train
from common import load, score, NEW
from evaluate import cohere_names
nano, snap, data = sys.argv[1:]
old = load_file(f"{nano}/model.safetensors"); new = cohere_names(load_file(snap), old)
small = {k for k, v in old.items() if v.is_floating_point() and v.ndim > 1 and v.float().pow(2).mean().sqrt() < .02}
rel = lambda ks: (sum((new[k].float() - old[k].float()).pow(2).sum() for k in ks) / sum(old[k].float().pow(2).sum() for k in ks)).sqrt().item()
rest = {k for k in old if old[k].is_floating_point()} - small
print("relative change: small", round(rel(small), 3), "rest", round(rel(rest), 4), flush=True)
table = train.arrow(data); src = table["source"].to_pylist(); sets = {}
for c in ("en", "nl", "el", "fr", "zh", "cy", "sw"):
    ix = [i for i, s in enumerate(src) if s == f"val-fleurs-{c}"][:24]
    sets[c] = [dict(r, reference=r["text"]) for r in train.rows_at(table, ix)]
work = Path(sys.argv[2]).parent / "swap"; work.mkdir(exist_ok=True)
import shutil
for f in Path(nano).iterdir():
    if f.is_file() and f.name != "model.safetensors" and not f.name.startswith("._"): shutil.copy(f, work / f.name)
from safetensors.torch import save_file
for name, keep in dict(nano=set(), trained=set(old), small_reset=rest, rest_reset=small).items():
    save_file({k: (new[k].to(old[k].dtype) if k in keep else old[k]).contiguous().clone() for k in old}, work / "model.safetensors", metadata={"format": "pt"})
    m, p = load(str(work), "mps")
    print(f"{name:12}", {c: round(score(m, p, rows, c)["wer"], 1) for c, rows in sets.items()}, flush=True)
    del m; torch.mps.empty_cache()
