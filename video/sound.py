"""Synthesize the sound effects named in film.json's cues and mix them under the voice.

One small family of sounds (tick, thock, whoosh, drop, chime), each placed so its loudest
point lands one frame after its picture cue, 14 dB or more under the voice. The mix is
normalised to -14 LUFS with peaks under -2 dBFS, the level X expects.
"""
import json
import os

import numpy as np
import pyloudnorm
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfilt

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = os.path.join(HERE, "build")
RATE = 48000
TARGET_LUFS, PEAK_CEILING = -14.0, 10 ** (-2.5 / 20)
rng = np.random.default_rng(0)


def clock(seconds):
    return np.arange(int(seconds * RATE)) / RATE


def bandpass(x, low, high):
    return sosfilt(butter(2, [low, high], btype="band", fs=RATE, output="sos"), x)


def tick():
    t = clock(.06)
    return np.sin(2 * np.pi * 1900 * t) * np.exp(-t / .008) + .3 * bandpass(rng.standard_normal(len(t)), 3000, 7000) * np.exp(-t / .004)


def thock():
    t = clock(.18)
    pitch = 150 + 90 * np.exp(-t / .02)
    return np.sin(2 * np.pi * np.cumsum(pitch) / RATE) * np.exp(-t / .05) + .2 * np.pad(tick(), (0, len(t) - len(tick())))


def whoosh():
    t = clock(.45)
    noise = rng.standard_normal(len(t))
    swept = .5 * bandpass(noise, 300, 1200) * (1 - t / .45) + .5 * bandpass(noise, 900, 3500) * (t / .45)
    return swept * np.hanning(len(t)) ** 2


def drop():
    t = clock(.4)
    pitch = 150 + 330 * np.exp(-t / .12)
    return np.sin(2 * np.pi * np.cumsum(pitch) / RATE) * np.minimum(t / .01, 1) * np.exp(-t / .14)


def chime():
    t = clock(.9)
    tone = np.sin(2 * np.pi * 880 * t) + .5 * np.sin(2 * np.pi * 1320 * t) + .25 * np.sin(2 * np.pi * 1760 * t)
    return tone * np.minimum(t / .004, 1) * np.exp(-t / .22)


# peak level of each effect relative to the voice's peak, in dB
EFFECTS = {"tick": (tick, -20), "thock": (thock, -15), "whoosh": (whoosh, -22), "drop": (drop, -16), "chime": (chime, -19)}


def master(mix):
    """`mix` as two identical channels at TARGET_LUFS with every sample under PEAK_CEILING."""
    meter = pyloudnorm.Meter(RATE)
    mix = np.stack([mix, mix], axis=1)   # loudness is defined on what plays, and two channels play 3 dB louder than one
    for _ in range(4):   # limiting lowers loudness a little, so gain and limit until both hold
        mix = mix * 10 ** ((TARGET_LUFS - meter.integrated_loudness(mix)) / 20)
        over = np.abs(mix) > .5 * PEAK_CEILING   # only the top half of the range is rounded off
        knee = .5 * PEAK_CEILING
        mix[over] = np.sign(mix[over]) * (knee + knee * np.tanh((np.abs(mix[over]) - knee) / knee))
    return mix


def main():
    timing = json.load(open(os.path.join(BUILD, "timing.json")))
    voice, rate = sf.read(os.path.join(BUILD, "voice.wav"))
    voice = resample_poly(voice, RATE, rate)
    mix = np.zeros(int(timing["duration"] * RATE) + RATE)
    mix[:len(voice)] = voice / np.abs(voice).max()
    count = 0
    for scene in timing["scenes"]:
        for cue, effect in scene["sfx"].items():
            make, level = EFFECTS[effect]
            sound = make()
            sound = sound / np.abs(sound).max() * 10 ** (level / 20)
            start = int((scene["cues"][cue] + 1 / timing["fps"]) * RATE) - int(np.abs(sound).argmax())
            mix[start:start + len(sound)] += sound
            count += 1
    mix = mix[:int(timing["duration"] * RATE)]
    mix = master(mix)
    sf.write(os.path.join(BUILD, "mix.wav"), mix, RATE)
    print(f"{count} effects, {count / timing['duration']:.2f} per second, "
          f"{pyloudnorm.Meter(RATE).integrated_loudness(mix):.1f} LUFS, peak {20 * np.log10(np.abs(mix).max()):.1f} dBFS")


if __name__ == "__main__":
    main()
