"""Score Studio: web app + API on one port (8000). A video goes in; Qwen2.5-VL watches it and writes a cue
sheet; ACE-Step 1.5 composes each cue; the music is mixed under (or instead of) the video's own sound."""
from __future__ import annotations

import logging
import shutil
import tempfile
import threading
import zipfile
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from starlette.background import BackgroundTask

from . import idle, media, pipeline, sheet, sound, store, voices

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
log = logging.getLogger("score")
STATIC = Path(__file__).parent / "static"
MAX_UPLOAD = 4 * 1024 ** 3
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".webm", ".mkv"}

app = FastAPI(title="Score Studio", docs_url=None, redoc_url=None)


@app.on_event("startup")
def _startup() -> None:
    store.PROJECTS.mkdir(parents=True, exist_ok=True)
    threading.Thread(target=pipeline.worker, daemon=True, name="worker").start()
    threading.Thread(target=pipeline.prefetch, daemon=True, name="prefetch").start()
    idle.start(is_busy=lambda: pipeline.active() or pipeline.models["state"] in ("checking", "downloading"))


@app.middleware("http")
async def _activity(request: Request, call_next):
    if request.url.path.startswith("/api/") and request.url.path != "/api/status" \
            and not request.url.path.startswith("/api/jobs/"):
        idle.touch()
    return await call_next(request)


def _p(pid: str) -> dict:
    try:
        return store.load(pid)
    except KeyError:
        raise HTTPException(404, "no such project")


def _job_of(pid: str) -> dict | None:
    js = [j for j in pipeline.jobs.values() if j["pid"] == pid]
    return max(js, key=lambda j: j["created"]) if js else None


def _submit(pid: str, kind: str, **kw) -> dict:
    try:
        return pipeline.submit(pid, kind, **kw)
    except RuntimeError as e:
        raise HTTPException(409, str(e))


# ------------------------------------------------------------------ pages and status
@app.get("/", response_class=HTMLResponse)
def index():
    return (STATIC / "index.html").read_text()


app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/health")
def health():
    return {"ok": True}


@app.get("/api/status")
def status():
    return {"idle": idle.info(), "models": pipeline.models, "default_quality": pipeline.DEFAULT_QUALITY, "user": store.USER, "volume": store.HAS_VOLUME,
            "fake": pipeline.FAKE, "busy": pipeline.active(),
            "queue": [{"id": j["id"], "pid": j["pid"], "kind": j["kind"], "status": j["status"]}
                      for j in pipeline.jobs.values() if j["status"] in ("queued", "running")]}


@app.post("/api/ping")
def ping():
    return {"ok": True}


@app.get("/api/jobs/{jid}")
def job(jid: str):
    j = pipeline.jobs.get(jid)
    if not j:
        raise HTTPException(404, "no such job")
    return {k: v for k, v in j.items() if k != "args"}


# ------------------------------------------------------------------ projects
@app.get("/api/projects")
def projects():
    return {"projects": store.listing()}


@app.get("/api/renders")
def renders():
    return {"renders": media.list_render_zips(store.RENDERS)}


async def _save_upload(up: UploadFile, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    size = 0
    with open(dest, "wb") as out:
        while chunk := await up.read(8 << 20):
            size += len(chunk)
            if size > MAX_UPLOAD:
                raise HTTPException(413, "the file is larger than 4 GB")
            out.write(chunk)


@app.post("/api/projects")
async def new_project(name: str = Form(""), note: str = Form(""), script: str = Form(""),
                      mode: str = Form("under"), takes: int = Form(2), render: str = Form(""),
                      quality: str = Form(""), sound_design: str = Form("1"), new_voices: str = Form("0"),
                      video: UploadFile | None = File(None), script_file: UploadFile | None = File(None),
                      render_zip: UploadFile | None = File(None)):
    if render_zip is not None and not render_zip.filename:
        render_zip = None
    if not video and not render and not render_zip:
        raise HTTPException(400, "choose a video file, a Render Studio render or a render .zip")
    if script_file is not None and script_file.filename:
        script = (await script_file.read(2_000_000)).decode("utf-8", "replace")
    upname = (render_zip.filename if render_zip else video.filename if video else "") or ""
    p = store.create(name or Path(upname or render).stem)
    d = store.PROJECTS / p["id"]
    try:
        if render_zip:
            # kept in the project: voices read the lines and voice slots from it again later
            if Path(upname).suffix.lower() != ".zip":
                raise HTTPException(400, "that is not a .zip file; upload the zip Render Studio gives you")
            d.mkdir(parents=True, exist_ok=True)
            await _save_upload(render_zip, d / voices.OWN_ZIP)
            try:
                zipfile.ZipFile(d / voices.OWN_ZIP).close()
            except zipfile.BadZipFile:
                raise HTTPException(400, "that zip is damaged or incomplete; try the upload again")
            try:
                info = media.open_render_zip(d / voices.OWN_ZIP, d)
            except ValueError:
                raise HTTPException(400, "that zip is not a Render Studio render (it has no final.mp4)")
            p.update(source="source.mp4", render=Path(upname).name, render_zip=voices.OWN_ZIP, shots=info["shots"])
        elif render:
            zp = Path(render).resolve()
            if store.RENDERS.resolve() not in zp.parents or zp.suffix != ".zip" or not zp.is_file():
                raise HTTPException(400, "that render was not found")
            info = media.open_render_zip(zp, d)
            p.update(source="source.mp4", render=zp.name, shots=info["shots"])
        else:
            ext = Path(video.filename or "video.mp4").suffix.lower()
            if ext not in VIDEO_EXT:
                raise HTTPException(400, f"not a video file ({ext}); use mp4, mov, webm or mkv")
            dest = d / f"source{ext}"
            await _save_upload(video, dest)
            p["source"] = dest.name
        p["video"] = media.probe(d / p["source"])
    except HTTPException:
        shutil.rmtree(d, ignore_errors=True)
        raise
    except Exception as e:                      # noqa: BLE001
        shutil.rmtree(d, ignore_errors=True)
        raise HTTPException(400, f"could not open the video: {e}")
    if p["video"]["duration"] < 10:
        shutil.rmtree(d, ignore_errors=True)
        raise HTTPException(400, "the video must be at least 10 seconds long")
    p.update(note=note.strip()[:1000], script_text=script[:200_000], takes=max(1, min(4, int(takes))),
             mode="replace" if mode == "replace" or not p["video"]["has_audio"] else "under")
    p["music_db"] = 0.0 if p["mode"] == "replace" else -8.0
    p["quality"] = quality if quality in pipeline.QUALITY else pipeline.DEFAULT_QUALITY
    p["sound"] = sound.new_cfg(sound_design == "1")
    if p["sound"]["enabled"]:
        p["music_db"] = sound.MUSIC_DB      # with ambience and effects under it, the score sits lower
    p["voices"] = {"enabled": new_voices == "1" and bool(p.get("render"))}
    store.save(p)
    j = _submit(p["id"], "score")
    return {"project": p, "job": j}


@app.get("/api/projects/{pid}")
def get_project(pid: str):
    p = _p(pid)
    j = _job_of(pid)
    return {"project": p, "job": {k: v for k, v in j.items() if k != "args"} if j else None}


@app.patch("/api/projects/{pid}")
async def patch_project(pid: str, request: Request):
    body = await request.json()
    p = _p(pid)
    for k in ("name", "note"):
        if isinstance(body.get(k), str):
            p[k] = body[k].strip()[:1000] or p[k]
    if body.get("quality") in pipeline.QUALITY:
        p["quality"] = body["quality"]
    if body.get("mode") in ("under", "replace"):
        p["mode"] = body["mode"]
    if "music_db" in body:
        p["music_db"] = max(-30.0, min(6.0, float(body["music_db"])))
    if isinstance(body.get("voices"), dict) and isinstance(body["voices"].get("enabled"), bool):
        voices.cfg(p)["enabled"] = body["voices"]["enabled"]
    if isinstance(body.get("sound"), dict):
        b, sc = body["sound"], sound.cfg(p)
        if isinstance(b.get("enabled"), bool):
            sc["enabled"] = b["enabled"]
        if b.get("keep") in sound.KEEP:
            sc["keep"] = b["keep"]
        for k, v in (b.get("levels") or {}).items():
            if k in sound.LEVELS:
                sc["levels"][k] = max(-40.0, min(12.0, float(v)))
    plan = p.setdefault("plan", {})
    changed_plan = False
    for k in ("style", "instruments"):
        if isinstance(body.get(k), str):
            plan[k] = body[k].strip()[:200]
            changed_plan = True
    if isinstance(body.get("key"), str) and sheet.clean_key(body["key"]):
        plan["key"] = sheet.clean_key(body["key"])
    if changed_plan:                            # captions follow the plan unless edited by hand
        for c in p.get("cues", []):
            if not c.get("edited"):
                c["caption"] = sheet.caption(plan, c)
    return {"project": store.save(p)}


@app.patch("/api/projects/{pid}/cues/{cid}")
async def patch_cue(pid: str, cid: int, request: Request):
    body = await request.json()
    p = _p(pid)
    c = next((c for c in p.get("cues", []) if c["id"] == cid), None)
    if not c:
        raise HTTPException(404, "no such cue")
    if isinstance(body.get("caption"), str) and body["caption"].strip():
        c["caption"], c["edited"] = body["caption"].strip()[:512], True
    if isinstance(body.get("mood"), str):
        c["mood"] = body["mood"].strip()[:80]
        if not c.get("edited"):
            c["caption"] = sheet.caption(p.get("plan", {}), c)
    if "intensity" in body:
        c["intensity"] = max(1, min(10, int(body["intensity"])))
        if not c.get("edited"):
            c["caption"] = sheet.caption(p.get("plan", {}), c)
    if "bpm" in body:
        c["bpm"] = sheet.clamp_bpm(body["bpm"], c["bpm"])
    if body.get("transition") in ("blend", "cut"):
        c["transition"] = body["transition"]
    if "take" in body:
        c["take"] = max(0, min(len(c.get("takes") or [1]) - 1, int(body["take"])))
    return {"project": store.save(p)}


def _sound_item(p: dict, iid: str) -> tuple[dict, dict]:
    sc = sound.cfg(p)
    kind, num = iid[:1], iid[1:]
    lst = sc["beds"] if kind == "b" else sc["spots"] if kind == "s" else None
    x = next((x for x in lst or [] if str(x["id"]) == num), None)
    if not x:
        raise HTTPException(404, "no such sound")
    return sc, x


@app.patch("/api/projects/{pid}/sound/{iid}")
async def patch_sound(pid: str, iid: str, request: Request):
    """Edit an ambience bed (b<id>: text, db) or an effect (s<id>: text, db, t, seconds, on)."""
    body = await request.json()
    p = _p(pid)
    sc, x = _sound_item(p, iid)
    if isinstance(body.get("text"), str) and body["text"].strip():
        x["text"] = body["text"].strip()[:160]
    if "db" in body:
        x["db"] = max(-30.0, min(12.0, float(body["db"])))
    if iid[0] == "s":
        dur = (p.get("video") or {}).get("duration") or 1e9
        if "t" in body:
            x["t"] = round(max(0.0, min(dur, float(body["t"]))), 2)
        if "seconds" in body:
            x["seconds"] = round(max(0.5, min(9.0, float(body["seconds"]))), 1)
        if isinstance(body.get("on"), bool):
            x["on"] = body["on"]
        sc["spots"].sort(key=lambda y: y["t"])
    return {"project": store.save(p)}


@app.post("/api/projects/{pid}/sound/spots")
async def add_spot(pid: str, request: Request):
    body = await request.json()
    p = _p(pid)
    sc = sound.cfg(p)
    text = str(body.get("text") or "").strip()[:160]
    if not text:
        raise HTTPException(400, "describe the sound")
    dur = (p.get("video") or {}).get("duration") or 1e9
    sc["spots"].append({"id": sound.next_spot_id(sc), "t": round(max(0.0, min(dur, float(body.get("t") or 0))), 2),
                        "text": text, "seconds": round(max(0.5, min(9.0, float(body.get("seconds") or 2))), 1),
                        "seed": 0, "db": 0.0, "on": True, "file": ""})
    sc["spots"].sort(key=lambda y: y["t"])
    return {"project": store.save(p)}


@app.delete("/api/projects/{pid}/sound/{iid}")
def delete_spot(pid: str, iid: str):
    p = _p(pid)
    if not iid.startswith("s"):
        raise HTTPException(400, "only effects can be removed")
    sc, x = _sound_item(p, iid)
    sc["spots"].remove(x)
    return {"project": store.save(p)}


@app.patch("/api/projects/{pid}/voices/lines/{lid}")
async def patch_line(pid: str, lid: int, request: Request):
    """Edit a dialogue line: text, how (delivery), speaker, start/end (its window), db, on."""
    body = await request.json()
    p = _p(pid)
    v = voices.cfg(p)
    ln = next((x for x in v["lines"] if x["id"] == lid), None)
    if not ln:
        raise HTTPException(404, "no such line")
    if isinstance(body.get("text"), str) and body["text"].strip():
        ln["text"] = " ".join(body["text"].split())[:400]
    if isinstance(body.get("how"), str):
        ln["how"] = body["how"].strip()[:160]
    if isinstance(body.get("speaker"), str):
        ln["speaker"] = body["speaker"].strip()[:60]
    dur = (p.get("video") or {}).get("duration") or 1e9
    if "start" in body:
        ln["start"] = round(max(0.0, min(dur, float(body["start"]))), 2)
    if "end" in body:
        ln["end"] = round(max(ln["start"] + 0.3, min(dur, float(body["end"]))), 2)
    if "db" in body:
        ln["db"] = max(-30.0, min(12.0, float(body["db"])))
    if isinstance(body.get("on"), bool):
        ln["on"] = body["on"]
    return {"project": store.save(p)}


@app.post("/api/projects/{pid}/voices/cast/{name}")
async def set_voice(pid: str, name: str, voice: UploadFile = File(...)):
    """Use an uploaded clip (3-15 s of clean speech) as a character's voice."""
    p = _p(pid)
    v = voices.cfg(p)
    if name not in v["cast"]:
        raise HTTPException(404, "no such speaker")
    d = store.pdir(pid)
    ext = Path(voice.filename or "voice.wav").suffix.lower()
    if ext not in voices.AUDIO_EXT:
        raise HTTPException(400, "use a WAV, MP3, FLAC, M4A or OGG file")
    raw = d / "voices" / f"upload_{voices._slug(name)}{ext}"
    raw.parent.mkdir(parents=True, exist_ok=True)
    raw.write_bytes(await voice.read(30_000_000))
    ref = d / "voices" / f"ref_{voices._slug(name)}.wav"
    try:
        media.run([media.FFMPEG, "-v", "error", "-y", "-i", str(raw), "-t", "15", "-ac", "1", "-ar", "24000", str(ref)])
    except Exception as e:                      # noqa: BLE001
        raise HTTPException(400, f"could not read that audio: {e}")
    v["cast"][name] = {"source": "custom", "ref": str(ref.relative_to(d)), "from": voice.filename or raw.name}
    return {"project": store.save(p)}


@app.post("/api/projects/{pid}/run")
async def run(pid: str, request: Request):
    """kind: score (continue), reread (watch again + new cues), recompose (all cues), regen (some cues),
    takes (re-join after choosing takes), remix (levels/mode only, fast), sound (make missing sounds + mix),
    redesign (spot the sound again from the reads), sound_regen (new versions of items ["b1", "s3"]),
    voices (speak missing lines + mix), revoice (read the lines from the script again), voice_regen (["l2"])."""
    body = await request.json()
    _p(pid)
    kind = body.get("kind")
    if kind not in ("score", "reread", "recompose", "regen", "takes", "remix", "sound", "redesign", "sound_regen",
                    "voices", "revoice", "voice_regen"):
        raise HTTPException(400, "unknown action")
    return {"job": _submit(pid, kind, cues=[int(x) for x in body.get("cues", [])],
                           items=[str(x)[:8] for x in body.get("items", [])])}


@app.delete("/api/projects/{pid}")
def delete_project(pid: str, confirm: str = ""):
    p = _p(pid)
    if confirm != p["name"]:
        raise HTTPException(400, "type the project's name to delete it")
    if (j := _job_of(pid)) and j["status"] in ("queued", "running"):
        raise HTTPException(409, "wait for its job to finish first")
    store.delete(pid)
    return {"ok": True}


@app.get("/api/projects/{pid}/file/{name:path}")
def project_file(pid: str, name: str):
    d = store.pdir(pid) if _p(pid) else None
    f = (d / name).resolve()
    allowed = f.parent == d.resolve() and (f.name.startswith("source.") or f.name in (
        "final.mp4", "score.wav", "cue_sheet.txt")) or (f.suffix == ".wav" and f.parent in (
        (d / "cues").resolve(), (d / "sound").resolve(), (d / "sound" / "beds").resolve(), (d / "sound" / "fx").resolve(),
        (d / "voices").resolve(), (d / "voices" / "lines").resolve()))
    if not allowed or not f.is_file():
        raise HTTPException(404, "not found")
    return FileResponse(f, filename=f.name if f.suffix != ".mp4" else None)


@app.get("/api/projects/{pid}/download")
def download(pid: str):
    p = _p(pid)
    d = store.pdir(pid)
    tmp = tempfile.NamedTemporaryFile(suffix=".zip", delete=False, dir=d)
    tmp.close()
    with zipfile.ZipFile(tmp.name, "w", zipfile.ZIP_STORED) as zf:
        for name in ("final.mp4", "score.wav", "cue_sheet.txt"):
            if (d / name).exists():
                zf.write(d / name, arcname=name)
        for c in p.get("cues", []):
            takes = c.get("takes") or []
            if takes:
                zf.write(d / "cues" / takes[c.get("take", 0)], arcname=f"cues/cue{c['id']:02d}.wav")
        for name in ("dialogue.wav", "ambience.wav", "effects.wav"):
            if sound.cfg(p)["enabled"] and (d / "sound" / name).exists():
                zf.write(d / "sound" / name, arcname=f"stems/{name}")
        if voices.cfg(p)["enabled"] and (d / "voices" / "voices.wav").exists():
            zf.write(d / "voices" / "voices.wav", arcname="stems/voices.wav")
        zf.write(d / "project.json", arcname="project.json")
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in p["name"])[:60] or "score"
    return FileResponse(tmp.name, filename=f"{safe}_score.zip", media_type="application/zip",
                        background=BackgroundTask(lambda: Path(tmp.name).unlink(missing_ok=True)))
