"""Projects on the network volume: <SCORE_DIR>/users/<STUDIO_USER>/<project id>/ with project.json,
the source video, the cue music, the score and the final mix. They survive the pod being deleted."""
from __future__ import annotations

import json
import os
import re
import shutil
import threading
import time
import uuid
from pathlib import Path

VOLUME = Path("/workspace")
HAS_VOLUME = VOLUME.is_dir() and os.path.ismount(VOLUME)
ROOT = Path(os.environ.get("SCORE_DIR") or (VOLUME / "score-studio" if HAS_VOLUME else Path("/root/score-studio")))
USER = re.sub(r"[^A-Za-z0-9_.-]", "_", os.environ.get("STUDIO_USER", "shared")) or "shared"
PROJECTS = ROOT / "users" / USER
RENDERS = Path(os.environ.get("RENDERS_DIR", str(VOLUME / "renders")))
ACE_CHECKPOINTS = Path(os.environ.get("ACE_CHECKPOINTS", str(ROOT / "ace" / "checkpoints")))
SAO_WEIGHTS = Path(os.environ.get("SAO_WEIGHTS", str(ROOT / "sao")))   # Stable Audio Open 1.0 (gated: HF_TOKEN)
QWEN_WEIGHTS = Path(os.environ.get("QWEN_WEIGHTS", str(VOLUME / "models" / "qwen2_5_vl" if HAS_VOLUME
                                                       else ROOT / "qwen2_5_vl")))
_lock = threading.Lock()


def pdir(pid: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{12}", pid or ""):
        raise KeyError(pid)
    d = PROJECTS / pid
    if not (d / "project.json").exists():
        raise KeyError(pid)
    return d


def load(pid: str) -> dict:
    return json.loads((pdir(pid) / "project.json").read_text())


def save(p: dict) -> dict:
    p["updated"] = time.time()
    d = PROJECTS / p["id"]
    d.mkdir(parents=True, exist_ok=True)
    with _lock:
        tmp = d / "project.json.tmp"
        tmp.write_text(json.dumps(p, indent=1))
        tmp.replace(d / "project.json")
    return p


def update(pid: str, **kw) -> dict:
    with _lock:
        p = json.loads((pdir(pid) / "project.json").read_text())
    p.update(kw)
    return save(p)


def create(name: str) -> dict:
    pid = uuid.uuid4().hex[:12]
    p = {"id": pid, "name": (name or "Untitled").strip()[:80] or "Untitled", "user": USER,
         "created": time.time(), "status": "new", "mode": "under", "quality": "", "music_db": -8.0, "takes": 2,
         "note": "", "script_text": "", "shots": [], "sections": [], "reads": [], "plan": {}, "cues": [],
         "joins": [], "outputs": {}, "error": "",
         "sound": {"enabled": False}, "voices": {"enabled": False}}
    (PROJECTS / pid).mkdir(parents=True, exist_ok=True)
    return save(p)


def listing() -> list[dict]:
    out = []
    if PROJECTS.is_dir():
        for f in PROJECTS.glob("*/project.json"):
            try:
                p = json.loads(f.read_text())
            except (OSError, ValueError):
                continue
            out.append({k: p.get(k) for k in ("id", "name", "created", "updated", "status", "error")}
                       | {"duration": (p.get("video") or {}).get("duration"), "cues": len(p.get("cues") or []),
                          "has_final": bool((p.get("outputs") or {}).get("final"))})
    return sorted(out, key=lambda r: -(r.get("updated") or 0))


def delete(pid: str) -> None:
    shutil.rmtree(pdir(pid))
