"""One Welsh and one Swahili clip through the GGUF build on this machine: python tests/pc_check.py [MODEL.gguf]"""
import json
import platform
import sys
import time
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
from common import errors, wave  # noqa: E402
import transcribe_cpp  # noqa: E402

path = sys.argv[1] if len(sys.argv) > 1 else None
if not path:
    from huggingface_hub import hf_hub_download
    path = hf_hub_download("Lucasgitguy-co/cohere-transcribe-2x2-nano-GGUF", "cohere-transcribe-2x2-nano-Q8_0.gguf")
session = transcribe_cpp.Model(path).session()
for code, reference in json.loads((here / "clips" / "text.json").read_text(encoding="utf-8")).items():
    x, start = wave((here / "clips" / f"{code}.flac").read_bytes()), time.time()
    text = session.run(x, language=code).text
    wrong, words = errors(reference, text, code)
    print(platform.system(), code, f"{wrong}/{words} words wrong, {len(x) / 16000 / (time.time() - start):.1f}x real time")
    print(ascii(text))
    assert wrong / words < 0.5, "too many errors: this build does not work here"
