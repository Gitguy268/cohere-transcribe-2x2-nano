"""Run label, fit, resume and snapshot on a miniature random model: python tests/tiny.py NANO DATA WORK"""
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import train  # noqa: E402
from transformers import AutoConfig, AutoModelForSpeechSeq2Seq  # noqa: E402

nano, data, work = map(Path, sys.argv[1:])
mini = work / "mini"
shutil.copytree(nano, mini, ignore=shutil.ignore_patterns("model.safetensors", "tests", ".cache", "._*"), dirs_exist_ok=True)
config = AutoConfig.from_pretrained(nano)
e, d, a = config.encoder_config, config.decoder_config, config.alignment_head_config
e.hidden_size, e.intermediate_size, e.num_attention_heads, e.subsampling_conv_channels = 32, 64, 4, 16
d.hidden_size, d.intermediate_size, d.num_attention_heads, d.num_key_value_heads, d.head_dim, d.encoder_hidden_size = 32, 64, 4, 2, 8, 32
a.hidden_size, e.num_key_value_heads, e.head_dim = 16, 4, 8
torch.manual_seed(0)
AutoModelForSpeechSeq2Seq.from_config(config).to(torch.bfloat16).save_pretrained(mini)

train.OLD_SHARE = 0.9  # so that a few steps meet the frozen models
train.WARMUP = 1
train.download = lambda repo, rev, dest: mini
train.STUDENT = train.FROZEN = train.KIND = "cpu"
full = train.load
train.load = lambda path, device, dtype=None: full(path, device, torch.float32)  # CPU cannot run fp16 convolutions well
train.torch.autocast = lambda *x, **k: torch.amp.autocast("cpu", enabled=False)
labels, table = work / "labels", train.arrow(data / "old.arrow")
labels.mkdir(parents=True, exist_ok=True)
rows = table.select(["path", "language", "text"]).to_pylist()
(labels / "old_labels.json").write_text(json.dumps({r["path"]: dict(language=r["language"], text=r["text"], keep=True) for r in rows}))
args = dict(data=data, labels=labels, hours=1, every=4, audio=40, workers=0, quick=True, lr=None, old_share=None, stop=None)
train.fit(SimpleNamespace(**args, out=work / "a", total=8, resume=None))
train.fit(SimpleNamespace(**args, out=work / "b", total=12, resume=work / "a" / "ckpt.pt"))
state = torch.load(work / "b" / "ckpt.pt", weights_only=False)["state"]
assert state == dict(step=12, epoch=0, batch=12), state
from evaluate import cohere_names  # noqa: E402
from safetensors.torch import load_file  # noqa: E402
start, end = load_file(mini / "model.safetensors"), load_file(work / "b" / "weights-000012" / "model.safetensors")
cohere_names(end, load_file(nano / "model.safetensors"))  # raises if a name is off
moved = {k for k in start if not torch.equal(start[k], end[k].to(start[k].dtype))}
assert not [k for k in moved if "running_" in k or "aux_ctc" in k], "frozen parts moved"
assert any("encoder.layers" in k for k in moved) and any("transf_decoder" in k for k in moved)
print("tiny run ok")
