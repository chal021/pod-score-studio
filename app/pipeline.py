"""The job queue (one GPU job at a time) and the steps of a score:

  prepare  probe the video, find its sections (Render Studio shots, else scene cuts, 3-20 s each)
  read     Qwen2.5-VL watches every section and plans the cues      (workers/read_video.py)
  compose  ACE-Step makes each cue and smooths the joins             (workers/make_music.py)
  sound    (sound design on) Demucs keeps the dialogue, Stable Audio Open makes ambience beds and effects
                                                                     (workers/make_sound.py, app/sound.py)
  voices   (voices on) the script's lines spoken again with IndexTTS-2, one voice per character  (app/voices.py,
                                                                     workers/make_voices.py)
  mix      loudness, then the music under (or instead of) the video's own sound, or the full sound design mix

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

from . import media, sheet, sound, store, voices

log = logging.getLogger("pipeline")
FAKE = os.environ.get("SCORE_FAKE") == "1"
WORKERS = Path(__file__).resolve().parents[1] / "workers"
PY = os.environ.get("WORKER_PYTHON", sys.executable)
TTS_PYTHONPATH = os.environ.get("TTS_PYTHONPATH", "/opt/deps-tts:/opt/index-tts")   # IndexTTS-2's own packages
INDEXTTS_DIR = Path(os.environ.get("INDEXTTS_DIR", "/workspace/models/index-tts/checkpoints_2"))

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
        if sound.cfg(store.load(pid))["enabled"]:
            design(job, store.load(pid), rebuild=True)
        if voices.cfg(store.load(pid))["enabled"] and store.load(pid).get("render"):
            speak(job, store.load(pid), rebuild=True)
    elif kind in ("voices", "revoice"):
        speak(job, p, rebuild=kind == "revoice")
    elif kind == "voice_regen":
        v = voices.cfg(p)
        want = set(a.get("items") or [])
        for ln in v["lines"]:
            if f"l{ln['id']}" in want:
                ln["seed"] = int(ln.get("seed", 0)) + 1
        store.update(pid, voices=v)
        speak(job, store.load(pid))
    elif kind in ("sound", "redesign"):
        design(job, p, rebuild=kind == "redesign", relisten=kind == "redesign")
    elif kind == "sound_regen":
        s = sound.cfg(p)
        want = set(a.get("items") or [])
        for x in s["beds"]:
            if f"b{x['id']}" in want:
                x["seed"] = int(x.get("seed", 0)) + 1
        for x in s["spots"]:
            if f"s{x['id']}" in want:
                x["seed"] = int(x.get("seed", 0)) + 1
        store.update(pid, sound=s)
        design(job, store.load(pid))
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


def _worker_run(job: dict, script: str, payload: dict, out: Path, base: int, span: int, label: str,
                pythonpath: str | None = None) -> dict:
    jf = out.with_suffix(".job.json")
    jf.write_text(json.dumps(payload))
    env = dict(os.environ)
    env["PYTHONPATH"] = pythonpath if pythonpath is not None else os.pathsep.join(
        x for x in (os.environ.get("WORKER_PYTHONPATH", ""), env.get("PYTHONPATH", "")) if x)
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


def design(job: dict, p: dict, rebuild: bool = False, relisten: bool = False) -> None:
    """Sound design: spot (if the reads have no sound notes yet, or relisten), separate the dialogue, make beds
    and effects."""
    d = store.pdir(p["id"])
    s = sound.cfg(p)
    (d / "sound").mkdir(exist_ok=True)
    info = p.get("video") or media.probe(d / p["source"])
    reads = p.get("reads") or []
    if not reads:
        raise RuntimeError("no read yet: watch the film first")
    if relisten or not all("ambience" in r for r in reads):
        _step(job, "Listening to the film...", 0, 100)
        if p.get("fitted_shots"):
            media.attach_script(p["sections"], p["fitted_shots"])     # the scene text, as the current code reads it
        if FAKE:
            got = {r["index"]: {"ambience": "light wind, distant birds", "sounds": [
                {"t": round(r["start"] + 1, 2), "what": "footsteps on gravel", "seconds": 2.0}]} for r in reads}
        else:
            wait_models(job)
            res = _worker_run(job, "read_video.py", {
                "mode": "sound", "video": str(d / p["source"]), "sections": p["sections"],
                "weights_dir": str(store.QWEN_WEIGHTS), "frames_dir": str(d / "frames"), "context": "",
                "fps": 1.0, "max_frames": 14}, d / "listen.json", 0, 40, "Listening")
            got = {r["index"]: r for r in res.get("reads", [])}
        for r in reads:
            g = got.get(r["index"]) or {}
            r["ambience"], r["sounds"] = g.get("ambience", ""), g.get("sounds", [])
        p["reads"] = reads
        rebuild = True
    if rebuild or not s["beds"]:
        sound.build(p)
    sep = None
    if info.get("has_audio"):
        orig = d / "sound" / "original.wav"
        if not orig.exists():
            media.extract_audio(d / p["source"], orig)
        if not (d / "sound" / "dialogue.wav").exists():
            sep = {"src": str(orig), "out": str(d / "sound" / "dialogue.wav")}
    items = sound.wanted(d, p)
    store.update(p["id"], reads=p["reads"], sound=s)
    errors = []
    if sep or items:
        _step(job, "Making the sound...", 40, 100)
        if FAKE:
            res = _fake_sound(sep, items)
        else:
            res = _worker_run(job, "make_sound.py", {
                "separate": sep, "items": items, "sao_dir": str(store.SAO_WEIGHTS), "steps": 100},
                d / "sound.json", 40, 55, "Sound")
        errors = res.get("errors", [])
    s["errors"] = [f"{Path(e['file']).name}: {e['error']}" for e in errors]
    store.update(p["id"], sound=s)


def ensure_dialogue(job: dict, p: dict) -> Path | None:
    """sound/dialogue.wav: the speech Demucs separates from the video's own sound (None without sound)."""
    d = store.pdir(p["id"])
    info = p.get("video") or media.probe(d / p["source"])
    if not info.get("has_audio"):
        return None
    (d / "sound").mkdir(exist_ok=True)
    orig, dlg = d / "sound" / "original.wav", d / "sound" / "dialogue.wav"
    if not orig.exists():
        media.extract_audio(d / p["source"], orig)
    if not dlg.exists():
        sep = {"src": str(orig), "out": str(dlg)}
        if FAKE:
            _fake_sound(sep, [])
        else:
            _worker_run(job, "make_sound.py", {"separate": sep, "items": [], "sao_dir": str(store.SAO_WEIGHTS)},
                        d / "separate.json", 0, 10, "Separating")
    return dlg


def speak(job: dict, p: dict, rebuild: bool = False) -> None:
    """Voices: read the lines from the render's shot prompts, time them on MiniMax's talking, give every speaker a
    voice (their slot, else their own lines in the video), then speak what is missing."""
    d = store.pdir(p["id"])
    v = voices.cfg(p)
    _step(job, "Reading the lines...", 0, 100)
    dlg = ensure_dialogue(job, p)
    if rebuild or not v["lines"]:
        zp = voices.find_zip(store.RENDERS, p.get("render", ""), d)
        if not zp:
            raise RuntimeError("voices need a Render Studio render: its shot prompts have the lines")
        info = voices.read_zip(zp, d)
        shots = p.get("fitted_shots") or []
        if not shots:
            raise RuntimeError("the render's shot lengths do not fit the video, so the lines cannot be timed")
        v["lines"] = voices.parse_lines(info, shots)
        voices.place(v["lines"], shots, dlg)
        v["slots"] = info["slots"]
        v["characters"] = info["characters"]
        v["cast"] = voices.cast(d, v["lines"], info["slots"], dlg, v.get("cast", {}))
    missing = {ln["speaker"] for ln in v["lines"]} - {k if k != "(unknown)" else "" for k in v["cast"]}
    if missing:
        v["cast"].update(voices.cast(d, [ln for ln in v["lines"] if ln["speaker"] in missing], v.get("slots", {}), dlg, {}))
    if not v["lines"]:
        v["errors"] = ["no <d>...</d> lines in this render's shot prompts"]
        store.update(p["id"], voices=v)
        return
    items = voices.wanted(d, v)
    store.update(p["id"], voices=v)
    errors = []
    if items:
        if FAKE:
            res = _fake_voices(items)
        else:
            res = _worker_run(job, "make_voices.py", {"model_dir": str(INDEXTTS_DIR), "items": items},
                              d / "voices.json", 10, 85, "Voices", pythonpath=TTS_PYTHONPATH)
        errors = res.get("errors", [])
    v["errors"] = [f"{Path(e['file']).name}: {e['error']}" for e in errors]
    store.update(p["id"], voices=v)


def _music(d: Path) -> Path | None:
    raw = d / "score_raw.wav"
    if not raw.exists():
        return None
    if not (d / "score.wav").exists() or (d / "score.wav").stat().st_mtime < raw.stat().st_mtime:
        media.loudnorm(raw, d / "score.wav")
    return d / "score.wav"


def mix(job: dict, p: dict) -> None:
    d = store.pdir(p["id"])
    _step(job, "Mixing...", 96, 100)
    info = p.get("video") or media.probe(d / p["source"])
    s = sound.cfg(p)
    v = voices.cfg(p)
    music = _music(d)
    use_sound = s["enabled"] and bool(s["beds"])
    use_voices = v["enabled"] and any(ln.get("file") for ln in v["lines"])
    if use_sound or use_voices:
        dur = float(info["duration"])
        if use_sound:
            s["notes"] = sound.assemble(d, p, dur)
        dlg, orig = d / "sound" / "dialogue.wav", d / "sound" / "original.wav"
        if use_voices:
            v["notes"] = voices.assemble(d, v, dur)
            keep = key = d / "voices" / "voices.wav"
        elif use_sound:
            keep = {"dialogue": dlg if dlg.exists() else None, "all": orig if orig.exists() else None}.get(s["keep"])
            key = dlg if dlg.exists() and s["keep"] != "none" else None
        else:
            keep, key = None, None
        media.mix_full(d / p["source"], d / "final.mp4", keep, key,
                       d / "sound" / "ambience.wav" if use_sound else None,
                       d / "sound" / "effects.wav" if use_sound else None, music, s["levels"],
                       float(p.get("music_db", -8)))
        store.update(p["id"], sound=s, voices=v)
    else:
        if not music:
            raise RuntimeError("no music yet")
        media.mix(d / p["source"], music, d / "final.mp4", p.get("mode", "under"),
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
    s = sound.cfg(p)
    if s["enabled"] and s["beds"]:
        lines += ["", f"Sound design (keep from the video: {s['keep']}):"]
        lines += [f"  ambience {_ts(b['start'])}-{_ts(b['end'])}  {b['text']}" for b in s["beds"]]
        lines += [f"  effect   {_ts(x['t'])}  {x['text']} ({x['seconds']} s)" for x in s["spots"] if x.get("on", True)]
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


def _fake_sound(sep: dict | None, items: list[dict]) -> dict:
    if sep:
        media.run([media.FFMPEG, "-v", "error", "-y", "-i", sep["src"], "-af", "highpass=f=300,lowpass=f=3400", sep["out"]])
    for it in items:
        Path(it["file"]).parent.mkdir(parents=True, exist_ok=True)
        media.run([media.FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i",
                   f"anoisesrc=color=pink:duration={it['seconds']}:sample_rate=44100:seed={it['seed'] % 1000}",
                   "-af", "volume=0.2", "-ac", "2", it["file"]])
    return {"made": [it["file"] for it in items], "errors": []}


def _fake_voices(items: list[dict]) -> dict:
    for it in items:
        Path(it["file"]).parent.mkdir(parents=True, exist_ok=True)
        secs = max(0.6, len(it["text"].split()) / 2.5)
        media.run([media.FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i",
                   f"sine=frequency={180 + it['seed'] % 200}:duration={secs:.2f}:sample_rate=24000", "-af", "volume=0.3",
                   it["file"]])
    return {"made": [it["file"] for it in items], "errors": []}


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
