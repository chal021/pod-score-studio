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

from . import idle, media, pipeline, sheet, store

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


@app.post("/api/projects")
async def new_project(name: str = Form(""), note: str = Form(""), script: str = Form(""),
                      mode: str = Form("under"), takes: int = Form(2), render: str = Form(""),
                      quality: str = Form(""),
                      video: UploadFile | None = File(None), script_file: UploadFile | None = File(None)):
    if not video and not render:
        raise HTTPException(400, "choose a video file or a Render Studio render")
    if script_file is not None and script_file.filename:
        script = (await script_file.read(2_000_000)).decode("utf-8", "replace")
    p = store.create(name or (Path(video.filename).stem if video and video.filename else Path(render).stem))
    d = store.PROJECTS / p["id"]
    try:
        if render:
            zp = Path(render).resolve()
            if store.RENDERS.resolve() not in zp.parents or zp.suffix != ".zip" or not zp.is_file():
                raise HTTPException(400, "that render was not found")
            info = media.open_render_zip(zp, d)
            p.update(source="source.mp4", render=zp.name, shots=info["shots"])
        else:
            ext = Path(video.filename or "video.mp4").suffix.lower()
            if ext not in VIDEO_EXT:
                raise HTTPException(400, f"not a video file ({ext}); use mp4, mov, webm or mkv")
            dest, size = d / f"source{ext}", 0
            with open(dest, "wb") as out:
                while chunk := await video.read(8 << 20):
                    size += len(chunk)
                    if size > MAX_UPLOAD:
                        raise HTTPException(413, "the video is larger than 4 GB")
                    out.write(chunk)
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


@app.post("/api/projects/{pid}/run")
async def run(pid: str, request: Request):
    """kind: score (continue), reread (watch again + new cues), recompose (all cues), regen (some cues),
    takes (re-join after choosing takes), remix (levels/mode only, fast)."""
    body = await request.json()
    _p(pid)
    kind = body.get("kind")
    if kind not in ("score", "reread", "recompose", "regen", "takes", "remix"):
        raise HTTPException(400, "unknown action")
    return {"job": _submit(pid, kind, cues=[int(x) for x in body.get("cues", [])])}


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
        "final.mp4", "score.wav", "cue_sheet.txt")) or (f.parent == (d / "cues").resolve() and f.suffix == ".wav")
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
        zf.write(d / "project.json", arcname="project.json")
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in p["name"])[:60] or "score"
    return FileResponse(tmp.name, filename=f"{safe}_score.zip", media_type="application/zip",
                        background=BackgroundTask(lambda: Path(tmp.name).unlink(missing_ok=True)))
