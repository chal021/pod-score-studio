"""The cue sheet: Qwen's plan (which sections belong to which musical cue, and what each cue does)
cleaned up by code so it always covers the whole video with cues ACE-Step can make (10 s or longer)."""
from __future__ import annotations

import re

MIN_CUE = 10.0          # ACE-Step's shortest output
KEYS = ["C", "C#", "Db", "D", "D#", "Eb", "E", "F", "F#", "Gb", "G", "G#", "Ab", "A", "A#", "Bb", "B"]


def clean_key(k: str) -> str:
    m = re.match(r"\s*([A-Ga-g])\s*([#b♯♭]?)\s*(maj(?:or)?|min(?:or)?|m)?", k or "")
    if not m:
        return ""
    root = m.group(1).upper() + m.group(2).replace("♯", "#").replace("♭", "b")
    minor = (m.group(3) or "").lower().startswith("m") and not (m.group(3) or "").lower().startswith("maj")
    return f"{root} {'minor' if minor else 'major'}"


def clamp_bpm(v, default: int = 90) -> int:
    try:
        return max(40, min(200, int(round(float(v)))))
    except (TypeError, ValueError):
        return default


def build_cues(sections: list[dict], plan: dict) -> list[dict]:
    """plan["cues"] = [{"sections": [i, ...], "mood", "intensity", "bpm", "description", "transition"}].
    Returns contiguous cues over all sections; missing sections join the cue before them; cues shorter
    than MIN_CUE are merged into the neighbour closest in intensity."""
    n = len(sections)
    owner = [-1] * n
    raw = plan.get("cues") if isinstance(plan.get("cues"), list) else []
    for ci, c in enumerate(raw):
        for s in (c.get("sections") or []):
            try:
                s = int(s)
            except (TypeError, ValueError):
                continue
            if 0 <= s < n and owner[s] < 0:
                owner[s] = ci
    for i in range(n):                               # gaps: belong to the previous cue (or the next)
        if owner[i] < 0:
            owner[i] = owner[i - 1] if i else next((o for o in owner if o >= 0), 0)
    groups: list[dict] = []
    for i in range(n):                               # contiguous runs; a cue that comes back later is a new cue
        if groups and groups[-1]["owner"] == owner[i]:
            groups[-1]["sections"].append(i)
        else:
            groups.append({"owner": owner[i], "sections": [i]})
    cues = []
    for g in groups:
        c = raw[g["owner"]] if 0 <= g["owner"] < len(raw) else {}
        secs = [sections[i] for i in g["sections"]]
        cues.append({
            "sections": g["sections"], "start": secs[0]["start"], "end": secs[-1]["end"],
            "mood": text_of(c.get("mood") or secs[0].get("mood"))[:80],
            "intensity": _int(c.get("intensity"), _avg(secs, "intensity")),
            "bpm": clamp_bpm(c.get("bpm"), clamp_bpm(plan.get("bpm"))),
            "description": text_of(c.get("description"))[:300],
            "transition": "cut" if str(c.get("transition", "")).lower().startswith("cut") else "blend",
        })
    total = sections[-1]["end"] if sections else 0
    if total >= MIN_CUE:                             # one 10 s+ cue at the least
        while len(cues) > 1 and min(c["end"] - c["start"] for c in cues) < MIN_CUE:
            i = min(range(len(cues)), key=lambda k: cues[k]["end"] - cues[k]["start"])
            if i == 0:
                j = 1
            elif i == len(cues) - 1:
                j = i - 1
            else:
                j = min((i - 1, i + 1), key=lambda k: abs(cues[k]["intensity"] - cues[i]["intensity"]))
            a, b = sorted((i, j))
            keep = cues[a] if cues[a]["end"] - cues[a]["start"] >= cues[b]["end"] - cues[b]["start"] else cues[b]
            cues[a] = dict(keep, sections=cues[a]["sections"] + cues[b]["sections"],
                           start=cues[a]["start"], end=cues[b]["end"],
                           transition=cues[b]["transition"] if keep is cues[a] else keep["transition"])
            del cues[b]
    for k, c in enumerate(cues):
        c["id"] = k + 1
        c.setdefault("take", 0)
        c["caption"] = caption(plan, c)
    return cues


def _int(v, default: int) -> int:
    try:
        return max(1, min(10, int(round(float(v)))))
    except (TypeError, ValueError):
        return default


def _avg(secs: list[dict], key: str) -> int:
    vals = [s.get(key) for s in secs if isinstance(s.get(key), (int, float))]
    return int(round(sum(vals) / len(vals))) if vals else 5


_ENERGY = {1: "very quiet, sparse", 2: "quiet, sparse", 3: "soft, restrained", 4: "gentle, steady",
           5: "moderate", 6: "building, rising energy", 7: "strong, driving", 8: "intense, powerful",
           9: "very intense, epic", 10: "climactic, overwhelming"}


def text_of(v) -> str:
    """Qwen sometimes answers a list where a phrase was asked for."""
    if isinstance(v, (list, tuple)):
        return ", ".join(str(x).strip() for x in v if str(x).strip())
    return str(v or "").strip()


def caption(plan: dict, cue: dict) -> str:
    """The text ACE-Step gets for a cue (max 512 characters)."""
    parts = ["instrumental cinematic film score", text_of(plan.get("style")),
             text_of(cue.get("mood")), _ENERGY.get(cue.get("intensity", 5), ""),
             text_of(plan.get("instruments")), text_of(cue.get("description")),
             "no vocals, no singing"]
    text = ", ".join(p.strip().rstrip(".") for p in parts if p and p.strip())
    return text[:512]
