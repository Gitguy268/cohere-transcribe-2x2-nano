"""Transcribe on a Mac: python mac_transcribe.py AUDIO [--language cy] [--model PATH_OR_REPO] [--words] [--clean]

mlx-audio checks the language against Cohere's 14, so this file adds cy and sw. Needs mlx-audio from GitHub.
"""
import argparse
import json

from mlx_audio.stt import load
from mlx_audio.stt.models.cohere_asr_v2.cohere_asr_v2 import Model

original = Model.prompt_tokens


def prompt_tokens(self, language="en", transcript_mode="verbatim"):
    if language not in ("cy", "sw"):
        return original(self, language, transcript_mode)
    return original(self, "auto", transcript_mode)[:-1] + [self._tokenizer.token_to_id(f"<|{language}|>")]


Model.prompt_tokens = prompt_tokens

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("audio")
    p.add_argument("--language", default="auto", help="cy, sw, one of Cohere's 14 codes, or auto")
    p.add_argument("--model", default="Lucasgitguy-co/cohere-transcribe-2x2-nano-MLX")
    p.add_argument("--words", action="store_true", help="print word times as JSON lines")
    p.add_argument("--clean", action="store_true", help="leave out fillers and repetitions")
    a = p.parse_args()
    result = load(a.model).generate(a.audio, language=a.language, word_timestamps=a.words,
                                    transcript_mode="clean" if a.clean else "verbatim")
    if a.words:
        for segment in result.segments:
            for word in segment["words"]:
                print(json.dumps(word, ensure_ascii=False))
    else:
        print(result.text)
