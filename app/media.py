"""Video and audio plumbing with ffmpeg: probe, scene cuts, sections, frames, the final mix,
and opening a Render Studio render zip (final.mp4 + exact shot lengths + each shot's prompt)."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import zipfile
from pathlib import Path

FFMPEG = shutil.which("ffmpeg") or "/usr/local/bin/ffmpeg"
FFPROBE = shutil.which("ffprobe") or "/usr/local/bin/ffprobe"

MIN_SECTION = 3.0      # shorter pieces are merged into a neighbour
MAX_SECTION = 20.0     # longer pieces are split, so Qwen looks closely enough


def run(cmd: list[str], timeout: float = 1800) -> subprocess.CompletedProcess:
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f"{Path(cmd[0]).name} failed: {r.stderr.strip()[-600:]}")
    return r


def probe(path: Path) -> dict:
    r = run([FFPROBE, "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)], 120)
    d = json.loads(r.stdout)
    v = next((s for s in d.get("streams", []) if s.get("codec_type") == "video"), None)
    if v is None:
        raise ValueError("no video stream in this file")
    a = next((s for s in d.get("streams", []) if s.get("codec_type") == "audio"), None)
    num, _, den = (v.get("avg_frame_rate") or v.get("r_frame_rate") or "24/1").partition("/")
    fps = float(num) / float(den or 1) if float(den or 1) else 24.0
    dur = float(d.get("format", {}).get("duration") or v.get("duration") or 0)
    return {"duration": round(dur, 3), "fps": round(fps, 3), "width": int(v.get("width", 0)),
            "height": int(v.get("height", 0)), "has_audio": a is not None}


def scene_cuts(path: Path, threshold: float = 0.35) -> list[float]:
    """Times of hard cuts (ffmpeg's scene score on a small copy of the picture)."""
    r = subprocess.run([FFMPEG, "-hide_banner", "-nostats", "-i", str(path), "-an", "-vf",
                        f"scale=320:-2,select='gt(scene,{threshold})',showinfo", "-f", "null", "-"],
                       capture_output=True, text=True, timeout=1800)
    return sorted({round(float(m), 2) for m in re.findall(r"pts_time:([0-9.]+)", r.stderr)})


def sections_from_bounds(duration: float, bounds: list[float]) -> list[dict]:
    """Cut points -> sections of MIN_SECTION..MAX_SECTION seconds covering the whole video."""
    pts = sorted({0.0, round(duration, 3), *[b for b in bounds if 0.5 < b < duration - 0.5]})
    segs = [[a, b] for a, b in zip(pts, pts[1:]) if b - a > 0.05]
    merged: list[list[float]] = []
    for s in segs:                                   # merge tiny pieces into the previous one
        if merged and (s[1] - s[0] < MIN_SECTION or merged[-1][1] - merged[-1][0] < MIN_SECTION):
            merged[-1][1] = s[1]
        else:
            merged.append(s)
    out = []
    for a, b in merged:                              # split long pieces evenly
        n = max(1, int(-(-(b - a) // MAX_SECTION)))
        step = (b - a) / n
        out += [[round(a + k * step, 3), round(a + (k + 1) * step, 3)] for k in range(n)]
    return [{"index": i, "start": a, "end": b} for i, (a, b) in enumerate(out)]


# ------------------------------------------------------------------ scripts
_MARKER = re.compile(r"^\s*\[([^\[\]]*?(\d+(?:\.\d+)?)\s*(?:seconds?|secs?|s)\b[^\[\]]*)\]\s*$", re.I | re.M)
_GLOBAL = re.compile(r"^\s*\[(?:style|sound|music)\s*:[^\]]*\]\s*$", re.I | re.M)


def script_shots(text: str) -> list[dict]:
    """Render Studio script -> [{label, seconds, text}] from its shot markers ("[Scene: X — 15 seconds]")."""
    text = _GLOBAL.sub("", text or "")
    ms = list(_MARKER.finditer(text))
    shots = []
    for i, m in enumerate(ms):
        body = text[m.end(): ms[i + 1].start() if i + 1 < len(ms) else len(text)].strip()
        label = re.sub(r"^(scene|shot)\s*:\s*", "", m.group(1), flags=re.I)
        label = re.split(r"\s+[—–-]+\s+|,", label)[0].strip()
        shots.append({"label": label[:60], "seconds": float(m.group(2)), "text": " ".join(body.split())})
    return shots


def fit_shots(shots: list[dict], duration: float) -> list[dict]:
    """Shot start/end times scaled onto the real video length (renders drift a little per shot).
    Empty when the script's total is not within 10% of the video."""
    total = sum(s["seconds"] for s in shots)
    if not shots or total <= 0 or abs(total - duration) > 0.1 * duration:
        return []
    k, t, out = duration / total, 0.0, []
    for s in shots:
        out.append(dict(s, start=round(t, 3), end=round(t + s["seconds"] * k, 3)))
        t += s["seconds"] * k
    out[-1]["end"] = round(duration, 3)
    return out


def scene_text(prompt: str) -> str:
    """The part of a Render Studio shot prompt that says what happens (and what we hear), without the boilerplate
    in front of it (file note, subject definitions, retention analysis, lighting rules)."""
    t = " ".join(str(prompt or "").split())
    i = t.find("detailed_description:")
    if i >= 0:
        t = t[i + len("detailed_description:"):]
        j = t.find("[Shot 1]")
        if j >= 0:
            t = t[j + len("[Shot 1]"):]
    t = re.sub(r"\bnon_diegetic_music:\s*\S+", "", t)
    return t.replace("overall_soundscape:", "Sound:").strip()


def attach_script(sections: list[dict], shots: list[dict]) -> None:
    """Give each section the text of the shots it overlaps (what happens there, from the script)."""
    for sec in sections:
        parts = [scene_text(s["text"]) for s in shots if s["start"] < sec["end"] - 0.2 and s["end"] > sec["start"] + 0.2]
        sec["script"] = " ".join(parts)[:1500]


# ------------------------------------------------------------------ render zips
def open_render_zip(zpath: Path, dest: Path) -> dict:
    """Unpack final.mp4 from a Render Studio zip, with the shot lengths and prompts.
    Shot lengths come from probing each shot clip (exact), falling back to the manifest."""
    dest.mkdir(parents=True, exist_ok=True)
    shots = []
    with zipfile.ZipFile(zpath) as zf:
        names = zf.namelist()
        if "final.mp4" not in names:
            raise ValueError("this zip has no final.mp4")
        with zf.open("final.mp4") as src, open(dest / "source.mp4", "wb") as out:
            shutil.copyfileobj(src, out, 8 << 20)
        clips = sorted(n for n in names if re.fullmatch(r"shots/shot\d+[^/]*\.mp4", n)
                       and "_3d" not in n)
        prompts = {re.match(r"shots/(shot\d+)", n).group(1): n for n in names
                   if re.fullmatch(r"shots/shot\d+_prompt\.txt", n)}
        tmp = dest / "_clip.mp4"
        for n in clips:
            key = re.match(r"shots/(shot\d+)", n).group(1)
            with zf.open(n) as src, open(tmp, "wb") as out:
                shutil.copyfileobj(src, out, 8 << 20)
            try:
                secs = probe(tmp)["duration"]
            finally:
                tmp.unlink(missing_ok=True)
            text = zf.read(prompts[key]).decode("utf-8", "replace") if key in prompts else ""
            shots.append({"label": key, "seconds": secs, "text": scene_text(text)[:3000]})
    return {"video": dest / "source.mp4", "shots": shots}


def list_render_zips(renders_dir: Path, limit: int = 60) -> list[dict]:
    out = []
    if renders_dir.is_dir():
        for z in renders_dir.glob("*/*.zip"):
            try:
                st = z.stat()
            except OSError:
                continue
            out.append({"path": str(z), "name": z.stem, "size": st.st_size, "mtime": st.st_mtime})
    return sorted(out, key=lambda r: -r["mtime"])[:limit]


# ------------------------------------------------------------------ frames
def frames(video: Path, start: float, end: float, n: int, out_dir: Path, width: int = 448) -> list[tuple[float, Path]]:
    """n frames evenly inside [start, end] as (time, jpg)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    n = max(1, n)
    step = (end - start) / n
    res = []
    for k in range(n):
        t = start + step * (k + 0.5)
        f = out_dir / f"f_{t:09.3f}.jpg"
        if not f.exists():
            run([FFMPEG, "-v", "error", "-y", "-ss", f"{t:.3f}", "-i", str(video), "-frames:v", "1",
                 "-vf", f"scale={width}:-2", "-q:v", "3", str(f)], 120)
        if f.exists():
            res.append((round(t, 2), f))
    return res


# ------------------------------------------------------------------ audio
def loudnorm(src: Path, dst: Path, lufs: float = -18.0) -> None:
    run([FFMPEG, "-v", "error", "-y", "-i", str(src), "-af", f"loudnorm=I={lufs}:TP=-1.5:LRA=11",
         "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", str(dst)])


def mix(video: Path, score: Path, out: Path, mode: str, music_db: float, has_audio: bool) -> None:
    """mode 'under': the video's own sound stays on top and the music ducks under it.
    mode 'replace': the music is the only sound."""
    base = [FFMPEG, "-v", "error", "-y", "-i", str(video), "-i", str(score)]
    tail = ["-map", "0:v:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart",
            "-shortest", str(out)]
    if mode == "under" and has_audio:
        fc = (f"[1:a]volume={music_db}dB,aformat=channel_layouts=stereo[m];"
              f"[0:a]aformat=sample_rates=48000:channel_layouts=stereo,asplit=2[o][k];"
              f"[m][k]sidechaincompress=threshold=0.04:ratio=6:attack=20:release=400[md];"
              f"[o][md]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.95[a]")
        run(base + ["-filter_complex", fc, "-map", "[a]"] + tail)
    else:
        run(base + ["-filter_complex", f"[1:a]volume={music_db}dB,alimiter=limit=0.95[a]", "-map", "[a]"] + tail)


def extract_audio(video: Path, out: Path) -> None:
    run([FFMPEG, "-v", "error", "-y", "-i", str(video), "-vn", "-ac", "2", "-ar", "48000", "-c:a", "pcm_s16le", str(out)])


def mix_full(video: Path, out: Path, keep: Path | None, key: Path | None, ambience: Path | None, effects: Path | None,
             music: Path | None, levels: dict, music_db: float) -> None:
    """Sound design mix: what is kept of the video's sound (dialogue, or all of it), ambience, effects and music.
    The music ducks under the dialogue (key), the ambience a little."""
    ins = [video]
    def add(f: Path) -> int:
        ins.append(f)
        return len(ins) - 1
    fmt = "aformat=sample_rates=48000:channel_layouts=stereo"
    parts, fc = [], []
    ki = add(key) if key else None
    if ki is not None:
        fc.append(f"[{ki}:a]{fmt},asplit=2[k1][k2]")
    if keep:
        i = add(keep)
        fc.append(f"[{i}:a]{fmt},volume={levels.get('dialogue', 0)}dB[kp]")
        parts.append("[kp]")
    if ambience:
        i = add(ambience)
        fc.append(f"[{i}:a]{fmt},volume={levels.get('ambience', 0)}dB[am0]")
        if ki is not None:
            fc.append("[am0][k1]sidechaincompress=threshold=0.05:ratio=3:attack=30:release=500[am]")
        else:
            fc.append("[am0]anull[am]")
        parts.append("[am]")
    elif ki is not None:
        fc.append("[k1]anullsink")
    if effects:
        i = add(effects)
        fc.append(f"[{i}:a]{fmt},volume={levels.get('effects', 0)}dB" + (",asplit=2[fx][fxk]" if music else "[fx]"))
        parts.append("[fx]")
    if music:
        i = add(music)
        fc.append(f"[{i}:a]{fmt},volume={music_db}dB[mu0]")
        # the music ducks under the dialogue, and a little under the effects so they are heard
        if ki is not None and effects:
            fc.append("[k2][fxk]amix=inputs=2:normalize=0[kk]")
            fc.append("[mu0][kk]sidechaincompress=threshold=0.04:ratio=6:attack=20:release=400[mu]")
        elif ki is not None:
            fc.append("[mu0][k2]sidechaincompress=threshold=0.04:ratio=6:attack=20:release=400[mu]")
        elif effects:
            fc.append("[mu0][fxk]sidechaincompress=threshold=0.06:ratio=3:attack=10:release=300[mu]")
        else:
            fc.append("[mu0]anull[mu]")
        parts.append("[mu]")
    elif ki is not None:
        fc.append("[k2]anullsink")
    fc.append("".join(parts) + f"amix=inputs={len(parts)}:duration=longest:normalize=0,alimiter=limit=0.95[a]")
    cmd = [FFMPEG, "-v", "error", "-y"]
    for f in ins:
        cmd += ["-i", str(f)]
    cmd += ["-filter_complex", ";".join(fc), "-map", "0:v:0", "-map", "[a]", "-c:v", "copy", "-c:a", "aac",
            "-b:a", "256k", "-movflags", "+faststart", "-shortest", str(out)]
    run(cmd)
