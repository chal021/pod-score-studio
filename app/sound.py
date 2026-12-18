"""Sound design: ambience beds and spot effects (Stable Audio Open 1.0), the video's dialogue kept (Demucs),
then everything mixed with the music.

  beds   one steady background sound per place: neighbouring sections whose ambience reads alike share a bed,
         and beds crossfade into each other
  spots  short effects at the moments Qwen saw something make a sound (editable, add your own)

Files (in the project folder):
  sound/dialogue.wav     the dialogue Demucs separated from the video's sound
  sound/original.wav     the video's own sound, as is
  sound/beds/*.wav       generated beds;  sound/fx/*.wav  generated effects (named by a hash of what made them)
  sound/ambience.wav, sound/effects.wav   the assembled stems at 48 kHz
"""
from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path

import numpy as np

SR = 48000
GEN_MAX = 47.0                  # Stable Audio Open 1.0 makes at most 47 s
BED_XF = 2.0                    # crossfade between beds, and when a bed loops
BED_RMS_DB = -30.0              # beds are levelled to this before their slider
SPOT_PEAK_DB = -6.0             # effects are levelled to this peak before their slider
KEEP = ("dialogue", "all", "none")
LEVELS = {"dialogue": 0.0, "ambience": -2.0, "effects": 0.0}
MUSIC_DB = -13.0                # the music's starting level when sound design is on (-8 without)

BED_PROMPT = "{text}, continuous background ambience, field recording, high quality, stereo"
BED_NEG = "music, melody, speech, voices, talking, singing, low quality, distorted"
BED_NEG_CROWD = "music, melody, singing, close-up speech, low quality, distorted"    # walla is the point here
CROWD = re.compile(r"\b(crowd\w*|murmur\w*|walla|tavern|pub|bar|market\w*|party|restaurant|cafe|busy)\b", re.I)
# picture words, not sounds: Stable Audio makes a vague drone from "candlelight, dim lighting, mysterious"
VISUAL = re.compile(r"\b(light\w*|lit|candle\w*|dim\w*|dark\w*|shadow\w*|colou?r\w*|bright\w*|glow\w*|"
                    r"mysterious|eerie|moody|gloomy|ominous|cozy|warm|cold|beautiful|scenic|view|visible)\b", re.I)
SILENT = re.compile(r"\b(flicker\w*|glow\w*|shimmer\w*|sparkl\w*|light\w*|shadow\w*|smil\w*|looks?|stares?|gaz\w*)\b", re.I)
SPOT_CANDIDATES = 3             # versions made per effect; the one with the clearest sound is kept
FX_VERSION = "v2"               # bump to remake effects made by an older recipe
SPOT_PROMPT = "{text}, single sound effect, foley, close, clean, isolated, high quality"
SPOT_NEG = "music, melody, speech, voices, talking, background noise, ambience, low quality, distorted"


def cfg(p: dict) -> dict:
    """The project's sound settings with defaults filled in (old projects have none: sound design off)."""
    s = p.setdefault("sound", {})
    s.setdefault("enabled", False)
    s.setdefault("keep", "dialogue")
    lv = s.setdefault("levels", {})
    for k, v in LEVELS.items():
        lv.setdefault(k, v)
    s.setdefault("beds", [])
    s.setdefault("spots", [])
    return s


def new_cfg(enabled: bool) -> dict:
    return {"enabled": enabled, "keep": "dialogue", "levels": dict(LEVELS), "beds": [], "spots": []}


# ------------------------------------------------------------------ spotting (from Qwen's reads)
def _words(t: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]+", (t or "").lower()) if len(w) > 2 and w not in
            {"the", "and", "with", "distant", "soft", "light", "gentle", "faint", "some", "sound", "sounds"}}


def ambience_text(t: str) -> str:
    """Only the phrases that name something you hear ("castle interior, candlelight" -> "castle interior")."""
    parts = [x.strip() for x in str(t or "").split(",") if x.strip() and not VISUAL.search(x)]
    return ", ".join(parts)[:160]


def alike(a: str, b: str) -> bool:
    wa, wb = _words(a), _words(b)
    if not wa or not wb:
        return not wa and not wb
    return len(wa & wb) / len(wa | wb) >= 0.5


def build(p: dict) -> None:
    """Beds and spots from the reads (replaces what was there)."""
    s = cfg(p)
    beds: list[dict] = []
    for r in p.get("reads", []):
        text = ambience_text(r.get("ambience"))
        if beds and (not text or alike(beds[-1]["text"], text)):
            beds[-1]["end"] = r["end"]
            continue
        beds.append({"id": len(beds) + 1, "start": r["start"], "end": r["end"],
                     "text": text or "quiet room tone", "seed": 0, "db": 0.0, "file": ""})
    if beds:
        beds[0]["start"] = 0.0
        dur = (p.get("video") or {}).get("duration") or beds[-1]["end"]
        beds[-1]["end"] = dur
    spots: list[dict] = []
    for r in p.get("reads", []):
        amb = _words(r.get("ambience") or "")
        for x in r.get("sounds") or []:
            w = _words(x["what"])
            if not w or len(w & amb) >= max(1, len(w) - 1):     # just the ambience again
                continue
            if SILENT.search(x["what"]):                       # seen, not heard: a candle flickering
                continue
            if any(abs(o["t"] - x["t"]) < 0.5 and alike(o["text"], x["what"]) for o in spots):
                continue
            spots.append({"id": len(spots) + 1, "t": x["t"], "text": x["what"], "seconds": x.get("seconds", 2.0),
                          "seed": 0, "db": 0.0, "on": True, "file": ""})
    spots.sort(key=lambda x: x["t"])
    for k, x in enumerate(spots):
        x["id"] = k + 1
    s["beds"], s["spots"] = beds, spots


def next_spot_id(s: dict) -> int:
    return max([x["id"] for x in s["spots"]] or [0]) + 1


# ------------------------------------------------------------------ what to generate
def bed_gen_len(b: dict) -> float:
    return round(min(GEN_MAX, b["end"] - b["start"] + BED_XF + 1), 1)


def spot_gen_len(x: dict) -> float:
    # Stable Audio Open makes poor, near-silent clicks when asked for 1-3 s: make longer, trim to the sound later
    return round(min(10.0, max(5.0, float(x["seconds"]) + 2.0)), 1)


def _name(kind: str, text: str, secs: float, seed: int) -> str:
    return f"{kind}_{hashlib.sha1(f'{kind}|{text}|{secs}|{seed}'.encode()).hexdigest()[:12]}.wav"


def wanted(d: Path, p: dict) -> list[dict]:
    """Generation items for every bed and active spot whose current file is missing; sets each one's file name."""
    s = cfg(p)
    items = []
    for b in s["beds"]:
        n = bed_gen_len(b)
        b["file"] = "beds/" + _name("bed", b["text"], n, b["seed"])
        if not (d / "sound" / b["file"]).exists():
            items.append({"file": str(d / "sound" / b["file"]), "prompt": BED_PROMPT.format(text=b["text"]),
                          "negative": BED_NEG_CROWD if CROWD.search(b["text"]) else BED_NEG, "seconds": n, "seed": 1000 * b["id"] + b["seed"], "what": f"ambience: {b['text']}"})
    for x in s["spots"]:
        n = spot_gen_len(x)
        x["file"] = "fx/" + _name("fx" + FX_VERSION, x["text"], n, x["seed"])
        if x.get("on", True) and not (d / "sound" / x["file"]).exists():
            items.append({"file": str(d / "sound" / x["file"]), "prompt": SPOT_PROMPT.format(text=x["text"]),
                          "negative": SPOT_NEG, "seconds": n, "seed": 7919 * x["id"] + x["seed"], "what": f"effect: {x['text']}",
                          "candidates": SPOT_CANDIDATES})
    return items


# ------------------------------------------------------------------ assembling the stems
def _load(f: Path) -> np.ndarray:
    import soundfile as sf
    x, sr = sf.read(str(f), dtype="float32", always_2d=True)
    if x.shape[1] == 1:
        x = np.repeat(x, 2, axis=1)
    x = x[:, :2]
    if sr != SR:
        from scipy.signal import resample_poly
        g = math.gcd(SR, sr)
        x = resample_poly(x, SR // g, sr // g, axis=0).astype(np.float32)
    return x


def _db(v: float) -> float:
    return 10 ** (v / 20)


def _loop(x: np.ndarray, n: int) -> np.ndarray:
    """x repeated with crossfades until it is n samples long."""
    if len(x) >= n:
        return x[:n]
    xf = min(int(BED_XF * SR), len(x) // 3)
    ramp = np.sqrt(np.linspace(0, 1, xf, dtype=np.float32))[:, None]
    out = x.copy()
    while len(out) < n:
        head = out[:-xf] if xf else out
        mixz = out[-xf:] * ramp[::-1] + x[:xf] * ramp if xf else np.zeros((0, 2), np.float32)
        out = np.concatenate([head, mixz, x[xf:]])
    return out[:n]


def _sound_end(x: np.ndarray) -> int:
    """Where the sound has died away: the last 20 ms frame within 35 dB of the loudest, plus a short tail."""
    hop = int(0.02 * SR)
    n = len(x) // hop
    if n == 0:
        return len(x)
    rms = np.sqrt((x[: n * hop].mean(axis=1).reshape(n, hop) ** 2).mean(axis=1) + 1e-12)
    db = 20 * np.log10(rms)
    loud = np.nonzero(db > db.max() - 35)[0]
    return min(len(x), (int(loud[-1]) + 1) * hop + int(0.25 * SR)) if len(loud) else len(x)


def _onset(x: np.ndarray) -> int:
    env = np.abs(x).max(axis=1)
    peak = float(env.max()) if len(env) else 0.0
    if peak <= 0:
        return 0
    i = int(np.argmax(env > 0.1 * peak))
    return max(0, i - int(0.01 * SR))


def assemble(d: Path, p: dict, duration: float) -> list[str]:
    """Write sound/ambience.wav and sound/effects.wav; returns notes about anything left out."""
    import soundfile as sf
    s = cfg(p)
    n = int(round(duration * SR))
    amb = np.zeros((n, 2), np.float32)
    fx = np.zeros((n, 2), np.float32)
    notes = []
    half = BED_XF / 2
    beds = s["beds"]
    for k, b in enumerate(beds):
        f = d / "sound" / (b.get("file") or "")
        if not b.get("file") or not f.is_file():
            notes.append(f"ambience {b['id']} not made yet")
            continue
        x = _load(f)
        active = x[int(0.5 * SR):] if len(x) > SR else x
        rms = float(np.sqrt((active ** 2).mean())) or 1e-6
        x = x * (_db(BED_RMS_DB) / rms) * _db(float(b.get("db", 0)))
        a = max(0.0, b["start"] - (half if k else 0))
        e = min(duration, b["end"] + (half if k < len(beds) - 1 else 0))
        i0, i1 = int(a * SR), int(e * SR)
        seg = _loop(x[int(0.3 * SR):] if len(x) > 2 * SR else x, i1 - i0).copy()
        xf = int(BED_XF * SR)
        if k and xf < len(seg):
            seg[:xf] *= np.sqrt(np.linspace(0, 1, xf, dtype=np.float32))[:, None]
        if k < len(beds) - 1 and xf < len(seg):
            seg[-xf:] *= np.sqrt(np.linspace(1, 0, xf, dtype=np.float32))[:, None]
        else:
            t = min(len(seg), int(0.5 * SR))
            seg[-t:] *= np.linspace(1, 0, t, dtype=np.float32)[:, None]
        amb[i0:i0 + len(seg)] += seg
    for x_ in s["spots"]:
        if not x_.get("on", True):
            continue
        f = d / "sound" / (x_.get("file") or "")
        if not x_.get("file") or not f.is_file():
            notes.append(f"effect {x_['id']} not made yet")
            continue
        x = _load(f)
        x = x[_onset(x):]
        x = x[: min(_sound_end(x), int((float(x_["seconds"]) + 1.0) * SR))].copy()
        t = min(len(x), int(0.3 * SR))
        if t:
            x[-t:] *= np.linspace(1, 0, t, dtype=np.float32)[:, None]
        peak = float(np.abs(x).max()) or 1e-6
        x = x * (_db(SPOT_PEAK_DB) / peak) * _db(float(x_.get("db", 0)))
        i0 = int(max(0.0, float(x_["t"])) * SR)
        if i0 >= n:
            continue
        x = x[: n - i0]
        fx[i0:i0 + len(x)] += x
    (d / "sound").mkdir(exist_ok=True)
    sf.write(str(d / "sound" / "ambience.wav"), amb, SR, subtype="FLOAT")
    sf.write(str(d / "sound" / "effects.wav"), fx, SR, subtype="FLOAT")
    return notes
