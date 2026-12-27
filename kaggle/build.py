"""Bundle the code into one private Kaggle script kernel and push it:
  python kaggle/build.py NAME [--gpu] [--source KERNEL ...] -- COMMAND ...   (commands are separated by a lone +)"""
import base64
import json
import os
import subprocess
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = [p.name for p in ROOT.glob("*.py") if not p.name.startswith("._")]
head, command = sys.argv[1:sys.argv.index("--")], sys.argv[sys.argv.index("--") + 1:]
name, gpu = head[0], "--gpu" in head
USER = os.environ["KAGGLE_USER"]
sources = head[head.index("--source") + 1:] if "--source" in head else []
job = ROOT / "kaggle" / f"job-{name}"
job.mkdir(exist_ok=True)
src = base64.b64encode(zlib.compress(json.dumps({f: (ROOT / f).read_text() for f in FILES}).encode(), 9)).decode()
commands = " ".join(command).split(" + ")
(job / "run.py").write_text(f"COMMANDS = {commands!r}\nSRC = {src!r}\n" + (ROOT / "kaggle" / "tail.py").read_text())
(job / "kernel-metadata.json").write_text(json.dumps(dict(
    id=f"{USER}/ct2x2-{name}", title=f"ct2x2 {name}", code_file="run.py", language="python",
    kernel_type="script", is_private=True, enable_gpu=gpu, enable_tpu=False, enable_internet=True,
    dataset_sources=[], competition_sources=[], model_sources=[],
    kernel_sources=[f"{USER}/ct2x2-{s}" for s in sources if s != "--gpu"]), indent=2))
subprocess.run(["kaggle", "kernels", "push", "-p", str(job)] + (["--accelerator", "NvidiaTeslaT4"] if gpu else []), check=True)
