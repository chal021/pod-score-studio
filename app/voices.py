"""Voices: the script's dialogue spoken again cleanly (IndexTTS-2), one consistent voice per character, placed
where MiniMax's own (often garbled) speech is.

  lines   every <d>[Language] words</d> in the shot prompts, with its speaker (the character label written
          before it) and the delivery around it ("his voice barely above a whisper")
  cast    each speaker's voice: their Render Studio voice slot (an Audios/ reference whose voice_for_subject
          names them) when there is one, else a clip of their own line cut from MiniMax's separated dialogue
  timing  MiniMax's separated dialogue shows where people talk in each shot; each new line goes into that
          window, stretched or squeezed a little (0.8-1.25x) to fit

Files (in the project folder): voices/ref_<name>.wav, voices/lines/*.wav (generated), voices/voices.wav (the stem).
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import zipfile
from pathlib import Path

import numpy as np

from . import media

SR = 48000
STRETCH = (0.8, 1.25)
LINE_RE = re.compile(r"<d>\s*(?:\[([^\]]{1,24})\])?\s*(.*?)\s*</d>", re.S | re.I)
SAYS_RE = re.compile(r"\b(says?|said|asks?|asked|shouts?|shouted|whispers?|whispered|replies|replied|"
                     r"yells?|yelled|calls?|called|mutters?|muttered|answers?|answered)\b", re.I)
AUDIO_EXT = {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".aac", ".opus"}


def cfg(p: dict) -> dict:
    v = p.setdefault("voices", {})
    v.setdefault("enabled", False)
    v.setdefault("lines", [])
    v.setdefault("cast", {})
    return v


# ------------------------------------------------------------------ the render zip
OWN_ZIP = "render.zip"          # an uploaded render zip, kept in the project folder


def find_zip(renders: Path, name: str, d: Path | None = None) -> Path | None:
    """The project's own uploaded zip first, else the render of that name on the volume."""
    if d is not None and (d / OWN_ZIP).is_file():
        return d / OWN_ZIP
    if not name:
        return None
    hits = sorted(renders.glob(f"*/{name}"))
    return hits[0] if hits else None


def read_zip(zp: Path, d: Path) -> dict:
    """Lines per shot, the character names, and the voice slots (copied to d/voices/slots/)."""
    out = {"shots": {}, "characters": [], "slots": {}}
    with zipfile.ZipFile(zp) as zf:
        names = zf.namelist()
        for n in names:
            m = re.fullmatch(r"references/Characters/([^/]+)\.json", n)
            if m:
                out["characters"].append(m.group(1))
        for n in names:
            m = re.fullmatch(r"shots/(shot\d+)_prompt\.txt", n)
            if m:
                out["shots"][m.group(1)] = zf.read(n).decode("utf-8", "replace")
        for n in names:
            m = re.fullmatch(r"references/Audios/([^/]+)\.json", n)
            if not m:
                continue
            try:
                side = json.loads(zf.read(n))
            except ValueError:
                continue
            who = str(side.get("voice_for_subject") or "").strip()
            audio = next((x for x in names if x.startswith(f"references/Audios/{m.group(1)}.")
                          and Path(x).suffix.lower() in AUDIO_EXT), None)
            if who and audio:
                dest = d / "voices" / "slots" / Path(audio).name
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(zf.read(audio))
                out["slots"][who.lower()] = str(dest.relative_to(d))
    return out


VERB_TAIL = re.compile(r"\s*(?:\(S\d+\))?\s*(?:(?:to|at|toward|towards) [^:<]{0,60}?)?\s*(?:\(S\d+\))?\s*[:,]?\s*$", re.I)


def _speaker(ctx: str, labels: list[str]) -> tuple[str, str]:
    """The character who speaks: the first label in the sentence before the line ("Elara turns to Alex and asks:"),
    and the delivery words between the name and the line ("his voice barely above a whisper")."""
    verb = next((m for m in reversed(list(SAYS_RE.finditer(ctx))) if VERB_TAIL.fullmatch(ctx[m.end():])
                 and not re.search(r"\b(?:a|an|the|his|her|their|its)\s+$", ctx[:m.start()], re.I)), None)
    head = ctx[:verb.start()] if verb else ctx
    best, start, end = "", len(head) + 1, -1
    for lab in labels:
        m = re.search(rf"\b{re.escape(lab)}\b", head, re.I)
        if m and m.start() < start:
            best, start, end = lab, m.start(), m.end()
    how = head[end:] if end >= 0 else ""
    how = re.sub(r"\(S\d+\)", "", how)
    how = re.sub(r"[\s,:;-]+", " ", how).strip(" .,:")
    how = re.sub(r"\s+and$", "", how)
    return best, (how if len(how.split()) >= 3 else "")[:120]


PRONOUN_RE = re.compile(r"\b(he|she|they|i|we)\s*(?:\(S\d+\))?\s*$", re.I)


def _last_subject(sents: list[str], labels: list[str]) -> str:
    """The character a sentence opens with ("Alucard talks to the bartender." -> Alucard), latest first.
    Sentences that open with something else ("Both the bartender and Alucard are...") are skipped."""
    for sent in reversed(sents):
        for lab in labels:
            if re.match(rf"\s*(?:the\s+)?{re.escape(lab)}\b", sent, re.I):
                return lab
    return ""


def _pronoun_how(sent: str) -> str:
    """Delivery words before "he says": "In a very calm voice he says," -> "In a very calm voice"."""
    verb = next((m for m in reversed(list(SAYS_RE.finditer(sent))) if VERB_TAIL.fullmatch(sent[m.end():])), None)
    if not verb:
        return ""
    head = sent[:verb.start()]
    if not PRONOUN_RE.search(head):
        return ""
    how = PRONOUN_RE.sub("", head)
    how = re.sub(r"[\s,:;-]+", " ", re.sub(r"\(S\d+\)", "", how)).strip(" .,:")
    return (how if len(how.split()) >= 2 else "")[:120]


def parse_lines(info: dict, shots: list[dict]) -> list[dict]:
    """Dialogue lines from the shot prompts, in film order. shots: the project's fitted shots (label, start, seconds)."""
    labels = sorted(info["characters"], key=len, reverse=True)
    lines = []
    for k, sh in enumerate(shots):
        text = info["shots"].get(sh.get("label", ""), "")
        prev_end = 0
        for m in LINE_RE.finditer(text):
            words = " ".join(m.group(2).split())
            if not words:
                continue
            ctx = text[max(prev_end, m.start() - 300):m.start()]
            sents = re.split(r"(?<=[.!?])\s+(?=[A-Z])", ctx)
            sent = sents[-1]
            who, how = _speaker(sent, labels)
            if not who:
                # "In a very calm voice he says," : the speaker is the last character who did something before
                who = _last_subject(sents[:-1], labels)
                how = _pronoun_how(sent) if who else ""
            if not who:
                who, _ = _speaker(ctx, labels)
                how = ""
            lines.append({"id": len(lines) + 1, "shot": k, "speaker": who, "lang": (m.group(1) or "English").strip(),
                          "text": words[:400], "how": how, "start": 0.0, "end": 0.0, "seed": 0, "db": 0.0,
                          "on": True, "file": ""})
            prev_end = m.end()
    return lines


# ------------------------------------------------------------------ where people talk
SHOT_RANGE_DB = 20     # talking is within this much of the shot's loudest speech; quieter is crowd chatter or bleed


def speech_segments(x: np.ndarray, sr: int, gap: float = 0.35, min_len: float = 0.25,
                    shots: list[tuple[float, float]] | None = None) -> list[tuple[float, float]]:
    mono = x.mean(axis=1) if x.ndim == 2 else x
    hop = int(0.02 * sr)
    n = len(mono) // hop
    if n == 0:
        return []
    rms = np.sqrt((mono[: n * hop].reshape(n, hop) ** 2).mean(axis=1) + 1e-12)
    db = 20 * np.log10(rms)
    thr = np.full(n, max(float(np.percentile(db, 99)) - 30, -50.0))
    for s0, s1 in shots or []:
        i0, i1 = int(s0 * sr / hop), min(n, int(s1 * sr / hop))
        if i1 - i0 > 10:
            # per shot: background talk (a crowd, a room full of people) is far quieter than the line itself
            thr[i0:i1] = np.maximum(thr[i0:i1], float(np.percentile(db[i0:i1], 99)) - SHOT_RANGE_DB)
    on = db > thr
    segs, i = [], 0
    while i < n:
        if on[i]:
            j = i
            while j < n and on[j]:
                j += 1
            segs.append([i * hop / sr, j * hop / sr])
            i = j
        else:
            i += 1
    merged: list[list[float]] = []
    for s in segs:
        if merged and s[0] - merged[-1][1] < gap:
            merged[-1][1] = s[1]
        else:
            merged.append(s)
    return [(a, b) for a, b in merged if b - a >= min_len]


def place(lines: list[dict], shots: list[dict], dialogue: Path | None) -> None:
    """Give every line a window (start, end) inside its shot, from where MiniMax's people talk."""
    segs_all: list[tuple[float, float]] = []
    if dialogue and dialogue.is_file():
        import soundfile as sf
        x, sr = sf.read(str(dialogue), dtype="float32", always_2d=True)
        segs_all = speech_segments(x, sr, shots=[(float(sh["start"]), float(sh.get("end", sh["start"] + sh["seconds"])))
                                                 for sh in shots])
    for k, sh in enumerate(shots):
        mine = [ln for ln in lines if ln["shot"] == k]
        if not mine:
            continue
        s0, s1 = float(sh["start"]), float(sh.get("end", sh["start"] + sh["seconds"]))
        segs = [(max(a, s0), min(b, s1)) for a, b in segs_all if b > s0 and a < s1]
        segs = [(a, b) for a, b in segs if b - a >= 0.2]
        words = [max(1, len(ln["text"].split())) for ln in mine]
        if len(segs) >= len(mine):
            gaps = sorted(range(1, len(segs)), key=lambda i: segs[i][0] - segs[i - 1][1], reverse=True)[: len(mine) - 1]
            cuts = [0] + sorted(gaps) + [len(segs)]
            for ln, a, b in zip(mine, cuts, cuts[1:]):
                ln["start"], ln["end"] = segs[a][0], segs[b - 1][1]
        elif segs:
            a, b = segs[0][0], segs[-1][1]
            t = a
            for ln, w in zip(mine, words):
                ln["start"], ln["end"] = t, t + (b - a) * w / sum(words)
                t = ln["end"]
        else:
            t = s0 + 0.3
            for ln, w in zip(mine, words):
                ln["start"], ln["end"] = t, min(s1, t + w / 2.5 + 0.3)
                t = ln["end"] + 0.3
        for ln in mine:
            ln["start"], ln["end"] = round(ln["start"], 2), round(max(ln["end"], ln["start"] + 0.4), 2)


# ------------------------------------------------------------------ each speaker's voice
def cast(d: Path, lines: list[dict], slots: dict, dialogue: Path | None, old: dict) -> dict:
    """name -> {"source": "slot" | "clip" | "none", "ref": path relative to d}. Keeps a reference the user chose."""
    out = {}
    (d / "voices").mkdir(exist_ok=True)
    for name in sorted({ln["speaker"] for ln in lines}):
        key = name or "(unknown)"
        if old.get(key, {}).get("source") == "custom" and (d / old[key]["ref"]).is_file():
            out[key] = old[key]
            continue
        dest = d / "voices" / f"ref_{_slug(key)}.wav"
        slot = slots.get(name.lower()) if name else None
        if slot and (d / slot).is_file():
            media.run([media.FFMPEG, "-v", "error", "-y", "-i", str(d / slot), "-t", "15", "-ac", "1", "-ar", "24000", str(dest)])
            out[key] = {"source": "slot", "ref": str(dest.relative_to(d)), "from": Path(slot).name}
            continue
        mine = sorted((ln for ln in lines if ln["speaker"] == name), key=lambda ln: -(ln["end"] - ln["start"]))
        if dialogue and dialogue.is_file() and mine:
            # the speaker's longest windows, up to ~12 s, joined
            parts, total = [], 0.0
            for ln in mine:
                if total >= 12:
                    break
                parts.append((ln["start"], min(ln["end"], ln["start"] + 12 - total)))
                total += parts[-1][1] - parts[-1][0]
            fc = "".join(f"[0:a]atrim={a:.2f}:{b:.2f},asetpts=N/SR/TB[p{i}];" for i, (a, b) in enumerate(parts))
            fc += "".join(f"[p{i}]" for i in range(len(parts))) + f"concat=n={len(parts)}:v=0:a=1,aformat=channel_layouts=mono[o]"
            media.run([media.FFMPEG, "-v", "error", "-y", "-i", str(dialogue), "-filter_complex", fc, "-map", "[o]",
                       "-ar", "24000", str(dest)])
            out[key] = {"source": "clip", "ref": str(dest.relative_to(d)), "from": f"{len(parts)} of their lines in the video"}
        else:
            out[key] = {"source": "none", "ref": ""}
    return out


def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", s)[:40] or "voice"


# ------------------------------------------------------------------ what to generate
def _sha(f: Path) -> str:
    return hashlib.sha1(f.read_bytes()).hexdigest()[:10] if f.is_file() else "none"


def wanted(d: Path, v: dict) -> list[dict]:
    items = []
    for ln in v["lines"]:
        c = v["cast"].get(ln["speaker"] or "(unknown)") or {}
        ref = d / c["ref"] if c.get("ref") else None
        if not ref or not ref.is_file():
            ln["file"] = ""
            continue
        key = json.dumps([ln["text"], ln.get("how", ""), _sha(ref), ln["seed"]])
        ln["file"] = f"lines/line_{hashlib.sha1(key.encode()).hexdigest()[:12]}.wav"
        if ln.get("on", True) and not (d / "voices" / ln["file"]).exists():
            items.append({"file": str(d / "voices" / ln["file"]), "ref": str(ref), "text": ln["text"],
                          "emo": ln.get("how", ""), "seed": 101 * ln["id"] + ln["seed"],
                          "what": f"{ln['speaker'] or 'someone'}: {ln['text'][:40]}"})
    return items


# ------------------------------------------------------------------ the stem
def assemble(d: Path, v: dict, duration: float) -> list[str]:
    import soundfile as sf
    n = int(round(duration * SR))
    out = np.zeros((n, 2), np.float32)
    notes = []
    for ln in v["lines"]:
        if not ln.get("on", True):
            continue
        f = d / "voices" / (ln.get("file") or "")
        if not ln.get("file") or not f.is_file():
            notes.append(f"line {ln['id']} not made yet")
            continue
        x, sr = sf.read(str(f), dtype="float32", always_2d=True)
        length = len(x) / sr
        target = max(0.4, ln["end"] - ln["start"])
        tempo = min(STRETCH[1], max(STRETCH[0], length / target))
        r = subprocess.run([media.FFMPEG, "-v", "error", "-i", str(f), "-af", f"atempo={tempo:.4f}", "-ac", "2",
                            "-ar", str(SR), "-f", "f32le", "-"], capture_output=True, check=True)
        y = np.frombuffer(r.stdout, np.float32).reshape(-1, 2)
        rms = float(np.sqrt((y ** 2).mean())) or 1e-6
        peak = float(np.abs(y).max()) or 1e-6
        y = y * min(10 ** (-20 / 20) / rms, 0.9 / peak) * 10 ** (float(ln.get("db", 0)) / 20)   # about -20 dBFS
        i0 = int(max(0.0, ln["start"]) * SR)
        y = y[: max(0, n - i0)]
        out[i0:i0 + len(y)] += y
        if length / tempo - target > 0.6:
            notes.append(f"line {ln['id']} is {length:.1f}s for a {target:.1f}s window")
    (d / "voices").mkdir(exist_ok=True)
    sf.write(str(d / "voices" / "voices.wav"), out, SR, subtype="FLOAT")
    return notes
