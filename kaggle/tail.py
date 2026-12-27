# Appended to COMMANDS and SRC by kaggle/build.py.
import base64
import json
import os
import subprocess
import sys
import zlib
from pathlib import Path

src = Path("/tmp/ct/src")
src.mkdir(parents=True, exist_ok=True)
for name, text in json.loads(zlib.decompress(base64.b64decode(SRC))).items():
    (src / name).write_text(text)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.27.1", "rapidfuzz", "soxr", "soundfile"], check=True)
os.environ.update(TOKENIZERS_PARALLELISM="false", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
subprocess.run("python --version; df -h /tmp /kaggle/working; free -g; nproc; nvidia-smi -L; find /kaggle/input -maxdepth 5 | head -40", shell=True)


def place(word):
    """@FILE is the folder under /kaggle/input that holds FILE (Kaggle's mount paths vary)."""
    return str(next(Path("/kaggle/input").rglob(word[1:])).parent) if word.startswith("@") else word


for command in COMMANDS:
    command = " ".join(map(place, command.split()))
    print("$", command, flush=True)
    subprocess.run([sys.executable, *command.split()], cwd=src, check=True)
