"""Speak film.json and derive the master clock from the speech.

Writes build/voice.wav and build/timing.js. Every scene boundary, caption and cue time in
the film comes from where the narrator actually says the anchor word, so picture, captions
and sound effects cannot drift from the voice.
"""
import json
import os
import re

import numpy as np
import soundfile as sf
from kokoro import KPipeline

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = os.path.join(HERE, "build")
RATE = 24000
CAPTION_MAX_CHARS = 64


def speak(pipeline, text, voice, speed):
    """Audio for `text` and its words as (word, start, end) in seconds."""
    audio, words, offset = [], [], 0.0
    for chunk in pipeline(text, voice=voice, speed=speed):
        a = chunk.audio.numpy()
        words += [(t.text, offset + t.start_ts, offset + t.end_ts) for t in chunk.tokens if t.start_ts is not None]
        audio.append(a)
        offset += len(a) / RATE
    return np.concatenate(audio), words


def cue_time(cue, words):
    """When the nth occurrence of the cue's anchor word starts."""
    hits = [start for word, start, _ in words if word.strip(".,:?'\"").lower() == cue["at"].lower()]
    if len(hits) < cue.get("nth", 1):
        raise ValueError(f"anchor word {cue['at']!r} not spoken in: {' '.join(w for w, _, _ in words)}")
    return hits[cue.get("nth", 1) - 1] + cue.get("plus", 0.0)


PUNCT = r"[.,:?!]|'s"


def caption_text(words):
    text = ""
    for word, _, _ in words:
        text += word if re.fullmatch(PUNCT, word) or not text else " " + word
    return re.sub(r"\b([A-Z]) (?=[A-Z]\b)", r"\1", text)  # "S F T" is spelled out for the voice only


def split_caption(words):
    """Halve a sentence until each part fits, preferring to break after a comma near the middle."""
    if len(caption_text(words)) <= CAPTION_MAX_CHARS:
        return [words]
    breaks = [i for i in range(1, len(words)) if not re.fullmatch(PUNCT, words[i][0])]
    after_comma = [i for i in breaks if words[i - 1][0] == ","]
    middle = len(words) / 2
    cut = min(after_comma or breaks, key=lambda i: abs(i - middle))
    if abs(cut - middle) > len(words) / 4:
        cut = min(breaks, key=lambda i: abs(i - middle))
    return split_caption(words[:cut]) + split_caption(words[cut:])


def captions(words):
    """On-screen lines: one per sentence, long sentences split."""
    sentences, current = [], []
    for word in words:
        current.append(word)
        if word[0] in (".", "?", "!", ":"):
            sentences.append(current)
            current = []
    if current:
        sentences.append(current)
    return [{"text": caption_text(part), "start": part[0][1], "end": part[-1][2]}
            for sentence in sentences for part in split_caption(sentence)]


def main():
    film = json.load(open(os.path.join(HERE, "film.json")))
    os.makedirs(BUILD, exist_ok=True)
    pipeline = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M")
    track, scenes, clock = [], [], 0.0
    for scene in film["scenes"]:
        audio, words = speak(pipeline, scene["say"], film["voice"], film["speed"])
        voice_at = clock + film["lead"]
        end = voice_at + len(audio) / RATE + film["gap"]
        scenes.append({
            "id": scene["id"], "start": clock, "end": end,
            "cues": {name: voice_at + cue_time(cue, words) for name, cue in scene["cues"].items()},
            "sfx": {name: cue["sfx"] for name, cue in scene["cues"].items() if "sfx" in cue},
            "captions": [{**c, "start": voice_at + c["start"], "end": voice_at + c["end"]} for c in captions(words)],
        })
        track += [np.zeros(int(film["lead"] * RATE), np.float32), audio, np.zeros(int(film["gap"] * RATE), np.float32)]
        clock = end
    scenes[-1]["end"] += film["tail"]
    track.append(np.zeros(int(film["tail"] * RATE), np.float32))
    timing = {"fps": film["fps"], "duration": scenes[-1]["end"], "scenes": scenes}
    sf.write(os.path.join(BUILD, "voice.wav"), np.concatenate(track), RATE)
    json.dump(timing, open(os.path.join(BUILD, "timing.json"), "w"), indent=1)
    open(os.path.join(BUILD, "timing.js"), "w").write("window.TIMING = " + json.dumps(timing) + ";\n")
    print(f"{timing['duration']:.1f} s, {len(scenes)} scenes")


if __name__ == "__main__":
    main()
