"""transcribe.cpp's own converter, told about cy and sw: python export_gguf.py TRANSCRIBE_CPP MODEL OUT.gguf
The runtime needs no patch: it reads the language list from the file."""
import importlib.util
import re
import sys
import unicodedata
from pathlib import Path

from transformers.models.cohere_asr_v2 import processing_cohere_asr_v2 as P

from common import NEW



def ctc_piece(piece):
    """A tokenizer piece as the word timestamp head knows it: no control characters, punctuation or symbols but '.'."""
    if re.fullmatch("<0x[0-9A-F]{2}>", piece):
        return piece
    body = unicodedata.normalize("NFKC", piece.replace("▁", " ")).casefold()
    body = "".join(c for c in body if c == "." or unicodedata.category(c)[0] not in "CPS").strip()
    return ("▁" if piece.startswith("▁") else "") + body if body else ""


# The converter was written for a pre-release of transformers. These names are gone from the released one; the
# converter itself checks the resulting vocabulary against the model's alignment_tokenizer.
P._normalize_ctc_piece, P.CTC_UNKNOWN_PIECE, P.SPM_WORD_START = ctc_piece, "<unk>", "▁"
P.TRANSCRIPT_MODES = ("verbatim", "clean")

repo, model, out = sys.argv[1:]
script = Path(repo) / "scripts" / "convert-cohere_v2.py"
sys.path.insert(0, str(script.parent))
spec = importlib.util.spec_from_file_location("convert_cohere_v2", script)
converter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(converter)
converter.CARD_LANGUAGES += list(NEW.values())
P.LANGUAGES |= set(NEW.values())
raise SystemExit(converter.main([str(script), model, out, "--variant", "cohere-transcribe-2x2-nano"]))
