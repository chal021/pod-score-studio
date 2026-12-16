"""The job queue (one GPU job at a time) and the steps of a score:

  prepare  probe the video, find its sections (Render Studio shots, else scene cuts, 3-20 s each)
  read     Qwen2.5-VL watches every section and plans the cues      (workers/read_video.py)
  compose  ACE-Step makes each cue and smooths the joins             (workers/make_music.py)
  mix      loudness, then the music under (or instead of) the video's own sound

The model steps run as separate processes so each one frees the GPU when it ends.
SCORE_FAKE=1 replaces both models with stand-ins (for testing the app without a GPU).
"""
from __future__ import annotations

import json
import logging
import os
import queue
import subprocess
import sys
import threading
import time
import traceback
import uuid
from pathlib import Path

from . import media, sheet, store

log = logging.getLogger("pipeline")
FAKE = os.environ.get("SCORE_FAKE") == "1"
WORKERS = Path(__file__).resolve().parents[1] / "workers"
PY = os.environ.get("WORKER_PYTHON", sys.executable)

# Quality levels: (ACE-Step music model, its 5 Hz planner LM). Weights beyond the main repo
# (2B turbo + 1.7B LM) download to the volume the first time a level is used.
QUALITY = {"fast": ("acestep-v15-turbo", "acestep-5Hz-lm-1.7B"),
           "high": ("acestep-v15-xl-turbo", "acestep-5Hz-lm-4B"),
           "best": ("acestep-v15-xl-sft", "acestep-5Hz-lm-4B")}
DEFAULT_QUALITY = os.environ.get("ACE_QUALITY", "high")
MAIN_PARTS = {"acestep-v15-turbo", "acestep-5Hz-lm-1.7B"}
_dl_lock = threading.Lock()

jobs: dict[str, dict] = {}
work: "queue.Queue[str]" = queue.Queue()
busy = threading.Event()
models = {"state": "checking", "detail": ""}


def submit(pid: str, kind: str, **args) -> dict:
    for j in jobs.values():
        if j["pid"] == pid and j["status"] in ("queued", "running"):
            raise RuntimeError("this project already has a job waiting or running")
    jid = uuid.uuid4().hex[:10]
    jobs[jid] = {"id": jid, "pid": pid, "kind": kind, "args": args, "status": "queued", "step": "Waiting...",
                 "done": 0, "total": 0, "error": "", "created": time.time()}
    work.put(jid)
    return jobs[jid]


def active() -> bool:
    return busy.is_set() or not work.empty()


def worker() -> None:
    while True:
        jid = work.get()
        job = jobs[jid]
        busy.set()
        job["status"] = "running"
        try:
            _run(job)
            job["status"] = "done"
            job["step"] = "Done"
        except Exception as e:                     # noqa: BLE001 - reported to the user
            log.error("job %s failed: %s", jid, traceback.format_exc())
            job["status"] = "error"
            job["error"] = str(e)[:800]
            try:
                store.update(job["pid"], status="error", error=job["error"])
            except KeyError:
                pass
        finally:
            busy.clear()


def _step(job: dict, msg: str, done: int | None = None, total: int | None = None) -> None:
    job["step"] = msg
    if done is not None:
        job["done"] = done
    if total is not None:
        job["total"] = total


def _run(job: dict) -> None:
    pid, kind, a = job["pid"], job["kind"], job["args"]
    p = store.load(pid)
    if kind in ("score", "reread"):
        if not p.get("sections") or kind == "reread":
            prepare(job, p)
            p = store.load(pid)
        read(job, p)
        p = store.load(pid)
        compose(job, p, regen=[c["id"] for c in p["cues"]] if kind == "reread" else None)
    elif kind == "recompose":
        compose(job, p, regen=[c["id"] for c in p["cues"]])
    elif kind == "regen":
        compose(job, p, regen=a.get("cues") or [])
    elif kind == "takes":
        compose(job, p, regen=[])
    elif kind != "remix":
        raise ValueError(f"unknown job {kind}")
    mix(job, store.load(pid))


# ------------------------------------------------------------------ steps
def prepare(job: dict, p: dict) -> None:
    _step(job, "Looking at the video...")
    d = store.pdir(p["id"])
    video = d / p["source"]
    info = media.probe(video)
    shots = media.fit_shots(p.get("shots") or media.script_shots(p.get("script_text", "")), info["duration"])
    if shots:
        bounds, how = [s["start"] for s in shots], f"{len(shots)} shots from the script"
    else:
        _step(job, "Finding the cuts...")
        bounds = media.scene_cuts(video)
        how = f"{len(bounds)} cuts found in the picture"
    sections = media.sections_from_bounds(info["duration"], bounds)
    if shots:
        media.attach_script(sections, shots)
    store.update(p["id"], video=info, sections=sections, fitted_shots=shots, sections_how=how, status="reading",
                 reads=[], plan={}, cues=[], error="")


def _worker_run(job: dict, script: str, payload: dict, out: Path, base: int, span: int, label: str) -> dict:
    jf = out.with_suffix(".job.json")
    jf.write_text(json.dumps(payload))
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(x for x in (os.environ.get("WORKER_PYTHONPATH", ""), env.get("PYTHONPATH", "")) if x)
    proc = subprocess.Popen([PY, "-u", str(WORKERS / script), str(jf), str(out)], stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, env=env, cwd=str(out.parent))
    tail: list[str] = []
    logf = out.with_suffix(".log")
    with open(logf, "w") as lf:
        for line in proc.stdout:
            lf.write(line)
            lf.flush()
            if line.startswith("PROGRESS "):
                parts = line.split(" ", 3)
                try:
                    d_, t_ = int(parts[1]), max(1, int(parts[2]))
                    _step(job, f"{label}: {parts[3].strip()}" if len(parts) > 3 else label,
                          base + round(span * d_ / t_), None)
                except (ValueError, IndexError):
                    pass
            else:
                tail = (tail + [line.rstrip()])[-25:]
    rc = proc.wait()
    if rc != 0 or not out.exists():
        err = next((x for x in reversed(tail) if "Error" in x or "error" in x), tail[-1] if tail else "")
        raise RuntimeError(f"{label} failed (exit {rc}): {err[-500:]}  (log: {logf.name})")
    return json.loads(out.read_text())


def read(job: dict, p: dict) -> None:
    d = store.pdir(p["id"])
    secs = p["sections"]
    _step(job, "Watching the film...", 0, 100)
    if FAKE:
        res = _fake_read(secs)
    else:
        wait_models(job)
        ctx = ""
        if p.get("script_text"):
            style = [ln for ln in p["script_text"].splitlines() if ln.strip().lower().startswith("[style:")]
            ctx = style[0].strip("[] ") if style else ""
        res = _worker_run(job, "read_video.py", {
            "video": str(d / p["source"]), "sections": secs, "note": p.get("note", ""),
            "weights_dir": str(store.QWEN_WEIGHTS), "frames_dir": str(d / "frames"), "context": ctx,
            "fps": 1.0, "max_frames": 14}, d / "read.json", 0, 40, "Watching")
    plan = res.get("plan") or {}
    for k in ("style", "instruments"):
        plan[k] = sheet.text_of(plan.get(k))[:200]
    plan["key"] = sheet.clean_key(sheet.text_of(plan.get("key"))) or "D minor"
    plan["bpm"] = sheet.clamp_bpm(plan.get("bpm"))
    reads = res.get("reads") or []
    for s, r in zip(secs, reads):
        s.update(mood=r.get("mood"), intensity=r.get("intensity"))
    cues = sheet.build_cues(secs, plan)
    store.update(p["id"], reads=reads, plan=plan, cues=cues, sections=secs, status="composing")


def compose(job: dict, p: dict, regen: list[int] | None) -> None:
    d = store.pdir(p["id"])
    if not p.get("cues"):
        raise RuntimeError("no cue sheet yet: read the film first")
    store.update(p["id"], status="composing", error="")
    _step(job, "Composing...", 40, 100)
    if FAKE:
        res = _fake_compose(d, p, regen)
    else:
        wait_models(job)
        dit, lm = QUALITY.get(p.get("quality") or DEFAULT_QUALITY, QUALITY[DEFAULT_QUALITY])
        dit, lm = os.environ.get("ACE_DIT") or dit, os.environ.get("ACE_LM", lm)
        ensure_ace(job, [x for x in (dit, lm) if x])
        res = _worker_run(job, "make_music.py", {
            "checkpoints": str(store.ACE_CHECKPOINTS), "out_dir": str(d), "key": p["plan"].get("key", ""),
            "timesig": "4", "takes": int(p.get("takes", 2)), "regen": regen, "repaint_joins": True,
            "lm": lm, "dit": dit,
            "cues": p["cues"]}, d / "music.json", 40, 55, "Composing")
    cues = p["cues"]
    for c in cues:
        st = res["cues"].get(str(c["id"])) or {}
        c["takes"] = st.get("takes", [])
        c["notes"] = st.get("notes", [])
        c["take"] = min(int(c.get("take", 0)), max(0, len(c["takes"]) - 1))
    store.update(p["id"], cues=cues, joins=res.get("joins", []), status="mixing")


def mix(job: dict, p: dict) -> None:
    d = store.pdir(p["id"])
    raw = d / "score_raw.wav"
    if not raw.exists():
        raise RuntimeError("no music yet")
    _step(job, "Mixing...", 96, 100)
    media.loudnorm(raw, d / "score.wav")
    info = p.get("video") or media.probe(d / p["source"])
    media.mix(d / p["source"], d / "score.wav", d / "final.mp4", p.get("mode", "under"),
              float(p.get("music_db", -8)), info.get("has_audio", False))
    (d / "cue_sheet.txt").write_text(cue_sheet_text(p))
    store.update(p["id"], outputs={"final": "final.mp4", "score": "score.wav", "at": time.time()},
                 status="done", error="")
    _step(job, "Done", 100, 100)


def cue_sheet_text(p: dict) -> str:
    plan = p.get("plan") or {}
    lines = [f"{p['name']}: cue sheet", f"Style: {plan.get('style', '')}", f"Instruments: {plan.get('instruments', '')}",
             f"Key: {plan.get('key', '')}   Base tempo: {plan.get('bpm', '')} BPM", ""]
    for c in p.get("cues", []):
        lines += [f"Cue {c['id']}  {_ts(c['start'])}-{_ts(c['end'])}  {c.get('mood', '')}  "
                  f"intensity {c.get('intensity')}  {c.get('bpm')} BPM  ({c.get('transition')})",
                  f"  {c.get('caption', '')}"]
    hits = [h for r in p.get("reads", []) for h in r.get("hits", [])]
    if hits:
        lines += ["", "Hit points:"] + [f"  {_ts(h['t'])}  {h['what']} (strength {h['strength']})" for h in hits]
    lines += ["", "What Qwen saw:"] + [f"  {_ts(r['start'])}-{_ts(r['end'])}  {r.get('summary', '')}"
                                       for r in p.get("reads", [])]
    return "\n".join(lines) + "\n"


def _ts(t: float) -> str:
    return f"{int(t // 60)}:{t % 60:04.1f}"


# ------------------------------------------------------------------ models on the volume
def prefetch() -> None:
    """Download the weights once (they stay on the network volume)."""
    if FAKE:
        models.update(state="ready", detail="fake models")
        return
    try:
        from huggingface_hub import snapshot_download
        models.update(state="downloading", detail="Qwen2.5-VL-7B (about 16 GB, once)")
        snapshot_download("Qwen/Qwen2.5-VL-7B-Instruct", cache_dir=str(store.QWEN_WEIGHTS),
                          allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"])
        models.update(state="downloading", detail="ACE-Step 1.5 (about 10 GB, once)")
        snapshot_download("ACE-Step/Ace-Step1.5", local_dir=str(store.ACE_CHECKPOINTS))
        models.update(state="ready", detail="")
    except Exception as e:                      # noqa: BLE001
        log.error("model download failed: %s", e)
        models.update(state="error", detail=str(e)[:300])


def ensure_ace(job: dict, names: list[str]) -> None:
    """Download ACE-Step sub-models (XL music models, the 4B LM) the first time they are needed."""
    from huggingface_hub import snapshot_download
    with _dl_lock:
        for name in names:
            if name in MAIN_PARTS or (store.ACE_CHECKPOINTS / name / "config.json").exists():
                continue
            _step(job, f"Downloading {name} (once, kept on the volume)...")
            snapshot_download(f"ACE-Step/{name}", local_dir=str(store.ACE_CHECKPOINTS / name))


def wait_models(job: dict) -> None:
    while models["state"] in ("checking", "downloading"):
        _step(job, f"Downloading models: {models['detail']}")
        time.sleep(3)
    if models["state"] == "error":
        raise RuntimeError(f"model download failed: {models['detail']}")


# ------------------------------------------------------------------ stand-ins (SCORE_FAKE=1)
_MOODS = [("calm wonder", 3, "slow"), ("rising tension", 6, "moderate"), ("frantic chase", 9, "fast"),
          ("quiet relief", 4, "slow")]


def _fake_read(secs: list[dict]) -> dict:
    reads = []
    for s in secs:
        mood, inten, pace = _MOODS[(s["index"] // 2) % len(_MOODS)]
        reads.append({"index": s["index"], "start": s["start"], "end": s["end"],
                      "summary": f"(test) something happens from {s['start']:.0f}s", "mood": mood,
                      "intensity": inten, "pace": pace,
                      "hits": [{"t": round(s["start"] + 1, 2), "what": "a door slams", "strength": 7}] if s["index"] == 1 else []})
        time.sleep(0.2)
    cues = [{"sections": [i for i in range(len(secs)) if i // 2 == k], "mood": _MOODS[k % 4][0],
             "intensity": _MOODS[k % 4][1], "bpm": 70 + 10 * (k % 4), "description": "test cue",
             "transition": "cut" if k == 2 else "blend"} for k in range((len(secs) + 1) // 2)]
    return {"reads": reads, "plan": {"style": "test orchestral", "instruments": "strings, piano",
                                      "key": "D minor", "bpm": 80, "cues": cues}}


def _fake_compose(d: Path, p: dict, regen: list[int] | None) -> dict:
    (d / "cues").mkdir(exist_ok=True)
    state = {}
    for c in p["cues"]:
        files = []
        for k in range(int(p.get("takes", 2))):
            f = d / "cues" / f"cue{c['id']:02d}_take{k + 1}.wav"
            if regen is None and f.exists() or (regen is not None and c["id"] not in regen and f.exists()):
                files.append(f.name)
                continue
            freq = 220 * (1 + 0.25 * ((c["id"] + k) % 5))
            media.run([media.FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i",
                       f"sine=frequency={freq}:duration={c['end'] - c['start'] + 2:.2f}:sample_rate=48000",
                       "-af", "volume=0.3", "-ac", "2", str(f)])
            files.append(f.name)
        state[str(c["id"])] = {"takes": files, "seeds": [0] * len(files)}
    parts = [d / "cues" / state[str(c["id"])]["takes"][min(int(c.get("take", 0)), len(state[str(c["id"])]["takes"]) - 1)]
             for c in p["cues"]]
    lens = [c["end"] - c["start"] for c in p["cues"]]
    inputs = sum((["-i", str(x)] for x in parts), [])
    fc = "".join(f"[{i}:a]atrim=0:{l:.3f},asetpts=N/SR/TB[a{i}];" for i, l in enumerate(lens))
    fc += "".join(f"[a{i}]" for i in range(len(parts))) + f"concat=n={len(parts)}:v=0:a=1[o]"
    media.run([media.FFMPEG, "-v", "error", "-y", *inputs, "-filter_complex", fc, "-map", "[o]", str(d / "score_raw.wav")])
    return {"cues": state, "joins": [{"t": c["start"], "mode": "crossfade", "why": "fake"} for c in p["cues"][1:]]}
