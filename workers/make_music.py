#!/usr/bin/env python3
"""Make the score with ACE-Step 1.5: one piece of music per cue at its exact length, then the joins.

  make_music.py JOB.json OUT.json
JOB: {"checkpoints", "out_dir", "key", "timesig", "takes", "regen": [cue ids] | null (null = all missing),
      "repaint_joins": true, "lm": "acestep-5Hz-lm-1.7B" | "", "dit": "acestep-v15-turbo",
      "cues": [{"id","start","end","caption","bpm","take","transition"}]}
OUT: {"cues": {id: {"takes": [file, ...], "seeds": [...]}}, "score": "score_raw.wav", "joins": [...]}

A blend join is smoothed with ACE-Step's repaint: a window around the join is regenerated so the music
flows from one cue into the next, then spliced back with short crossfades. A cut join is a quick fade.
Repainted joins are cached by (cue, take) pairs, so changing one cue only redoes its own two joins.
Prints "PROGRESS <done> <total> <message>". Runs as its own process (GPU memory freed on exit).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 48000
TAIL = 2.0          # each cue is made this much longer, for the crossfade into the next one
XF_BLEND = 1.0      # crossfade at a blend join (before any repaint)
XF_CUT = 0.08       # a cut join: just enough to avoid a click
REPAINT_HALF = 4.0  # seconds regenerated on each side of a blend join
WINDOW_HALF = 14.0  # context given to the repaint on each side
SPLICE_XF = 0.5


def progress(done: int, total: int, msg: str) -> None:
    print(f"PROGRESS {done} {total} {msg}", flush=True)


def eq_fades(n: int) -> tuple[np.ndarray, np.ndarray]:
    t = np.linspace(0.0, 1.0, max(n, 1), dtype=np.float32)
    return np.cos(t * np.pi / 2)[:, None], np.sin(t * np.pi / 2)[:, None]


def to_np(tensor) -> np.ndarray:
    a = tensor.detach().float().cpu().numpy()
    a = a.T if a.ndim == 2 and a.shape[0] <= 2 else a      # -> [samples, channels]
    if a.ndim == 1:
        a = a[:, None]
    if a.shape[1] == 1:
        a = np.repeat(a, 2, axis=1)
    return a.astype(np.float32)


class Ace:
    def __init__(self, job: dict):
        root = Path(job["checkpoints"]).parent
        os.environ.setdefault("ACESTEP_CHECKPOINTS_DIR", job["checkpoints"])
        from acestep.handler import AceStepHandler
        from acestep.inference import GenerationConfig, GenerationParams, generate_music
        from acestep.llm_inference import LLMHandler
        self.P, self.C, self.gen = GenerationParams, GenerationConfig, generate_music
        self.dit = AceStepHandler()
        msg, ok = self.dit.initialize_service(project_root=str(root), config_path=job.get("dit") or "acestep-v15-turbo",
                                              device="cuda", offload_to_cpu=False)
        if not ok:
            raise RuntimeError(f"ACE-Step DiT failed to load: {msg}")
        self.llm = None
        if job.get("lm"):
            llm = LLMHandler()
            msg, ok = llm.initialize(checkpoint_dir=job["checkpoints"], lm_model_path=job["lm"], backend="pt",
                                     device="cuda", offload_to_cpu=False, dtype=None)
            if ok:
                self.llm = llm
            else:
                print(f"LM not loaded ({msg}); making music without it", flush=True)
        self.turbo = "turbo" in (job.get("dit") or "acestep-v15-turbo")

    def run(self, n: int, **kw) -> list[tuple[np.ndarray, int]]:
        params = self.P(lyrics="[Instrumental]", instrumental=True, vocal_language="unknown",
                        inference_steps=8 if self.turbo else 50, shift=3.0 if self.turbo else 1.0,
                        use_cot_caption=False, use_cot_language=False, use_cot_metas=False, **kw)
        res = self.gen(self.dit, self.llm, params, self.C(batch_size=n, audio_format="wav"), save_dir=None)
        if not res.success:
            raise RuntimeError(f"ACE-Step failed: {res.error or res.status_message}")
        out = []
        for a in res.audios:
            x = to_np(a["tensor"])
            if a.get("sample_rate", SR) != SR:
                raise RuntimeError(f"unexpected sample rate {a.get('sample_rate')}")
            out.append((x, int((a.get("params") or {}).get("seed", -1))))
        return out


def cue_len(c: dict) -> float:
    return c["end"] - c["start"]


SLACK = 6.0          # asked for on top of what is needed: ACE-Step often ends its piece early
QUIET_DB = -42.0     # below this (0.5 s RMS) counts as the music having ended


def music_end(x: np.ndarray) -> float:
    """Seconds until the last half-second that still has music in it."""
    m = x.mean(axis=1)
    w = SR // 2
    n = len(m) // w
    if n == 0:
        return 0.0
    rms = np.sqrt(np.mean(m[: n * w].reshape(n, w) ** 2, axis=1) + 1e-12)
    loud = np.nonzero(20 * np.log10(rms) > QUIET_DB)[0]
    return float((loud[-1] + 1) * w / SR) if len(loud) else 0.0


def fill_to(ace: "Ace", x: np.ndarray, need: float, cue: dict, job: dict) -> tuple[np.ndarray, str]:
    """If the music ends before `need` seconds, continue it with a repaint over the silent part."""
    note = ""
    for attempt in range(2):
        end = music_end(x)
        if end >= need - 0.25:
            return x, note
        total = max(need + 1.0, 10.0)
        src = np.zeros((int(total * SR), 2), dtype=np.float32)
        src[: min(len(x), len(src))] = x[: len(src)]
        start = max(0.0, end - 2.5)
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "src.wav"
            sf.write(f, src, SR, subtype="PCM_24")
            (y, _), = ace.run(1, task_type="repaint", src_audio=str(f), repainting_start=round(start, 3),
                              repainting_end=round(total, 3), chunk_mask_mode="explicit",
                              caption=(cue["caption"] + ", the music keeps going, no ending")[:512],
                              bpm=int(cue["bpm"]), keyscale=job.get("key") or "",
                              timesignature=job.get("timesig") or "4", duration=round(total, 3), thinking=False)
        x = y
        note = f"continued from {end:.1f}s"
    end = music_end(x)
    return x, note + (f" (still ends at {end:.1f}s)" if end < need - 0.25 else "")


def main() -> int:
    job = json.loads(Path(sys.argv[1]).read_text())
    out_dir = Path(job["out_dir"])
    (out_dir / "cues").mkdir(parents=True, exist_ok=True)
    (out_dir / "joins").mkdir(parents=True, exist_ok=True)
    cues = job["cues"]
    state = json.loads((out_dir / "cues" / "index.json").read_text()) if (out_dir / "cues" / "index.json").exists() else {}
    regen = job.get("regen")
    todo = [c for c in cues if (regen is None and not state.get(str(c["id"]), {}).get("takes"))
            or (regen is not None and c["id"] in regen)]
    blend_joins = [k for k in range(1, len(cues)) if cues[k].get("transition") != "cut"] if job.get("repaint_joins", True) else []
    steps = len(todo) + len(blend_joins) + 2
    progress(0, steps, "Loading ACE-Step 1.5...")
    ace = Ace(job)
    done = 1

    # 1. music for each cue
    for c in todo:
        progress(done, steps, f"Composing cue {c['id']} ({c['start']:.0f}-{c['end']:.0f}s)")
        last = c is cues[-1]
        need = max(10.0, cue_len(c) + (0.0 if last else TAIL))
        takes = ace.run(max(1, int(job.get("takes", 2))), task_type="text2music", caption=c["caption"],
                        bpm=int(c["bpm"]), keyscale=job.get("key") or "", timesignature=job.get("timesig") or "4",
                        duration=round(min(600.0, need + SLACK), 2), thinking=ace.llm is not None)
        files, seeds, notes = [], [], []
        for k, (x, seed) in enumerate(takes):
            # the last cue may end on its own a little before the film does
            x, note = fill_to(ace, x, need - (2.0 if last else 0.0), c, job)
            f = out_dir / "cues" / f"cue{c['id']:02d}_take{k + 1}.wav"
            sf.write(f, x, SR, subtype="PCM_24")
            files.append(f.name)
            seeds.append(seed)
            notes.append(note)
            if note:
                print(f"cue {c['id']} take {k + 1}: {note}", flush=True)
        state[str(c["id"])] = {"takes": files, "seeds": seeds, "caption": c["caption"], "notes": notes}
        (out_dir / "cues" / "index.json").write_text(json.dumps(state, indent=1))
        done += 1

    # 2. lay the cues end to end with crossfades
    progress(done, steps, "Joining the cues...")
    total = cues[-1]["end"]
    n_total = int(round(total * SR))
    score = np.zeros((n_total + int(TAIL * SR), 2), dtype=np.float32)
    for k, c in enumerate(cues):
        takes = state[str(c["id"])]["takes"]
        x, _ = sf.read(out_dir / "cues" / takes[min(int(c.get("take", 0)), len(takes) - 1)], dtype="float32", always_2d=True)
        if x.shape[1] == 1:
            x = np.repeat(x, 2, axis=1)
        s0 = int(round(c["start"] * SR))
        xf_in = 0 if k == 0 else int((XF_CUT if c.get("transition") == "cut" else XF_BLEND) * SR)
        nxt = cues[k + 1] if k + 1 < len(cues) else None
        xf_out = 0 if nxt is None else int((XF_CUT if nxt.get("transition") == "cut" else XF_BLEND) * SR)
        n = min(len(x), int(round(cue_len(c) * SR)) + xf_out)
        seg = x[:n].copy()
        if xf_in:
            seg[:xf_in] *= eq_fades(xf_in)[1]
        if xf_out and n > xf_out:
            seg[n - xf_out:n] *= eq_fades(xf_out)[0]
        score[s0:s0 + n] += seg[: len(score) - s0]
    score = score[:n_total]
    done += 1

    # 3. smooth each blend join with a repaint (cached per cue/take pair)
    joins = []
    for k in blend_joins:
        a, b = cues[k - 1], cues[k]
        t = b["start"]
        key = hashlib.sha1(json.dumps([job.get("dit"), a["id"], a.get("take", 0), state[str(a["id"])].get("seeds"), a["caption"],
                                       b["id"], b.get("take", 0), state[str(b["id"])].get("seeds"), b["caption"],
                                       t]).encode()).hexdigest()[:16]
        cache = out_dir / "joins" / f"join{k:02d}_{key}.wav"
        progress(done, steps, f"Smoothing the join at {t:.0f}s")
        lo, hi = t - SPLICE_XF - REPAINT_HALF, t + REPAINT_HALF + SPLICE_XF
        if lo < 0.5 or hi > total - 0.5:
            joins.append({"t": t, "mode": "crossfade", "why": "too close to the start or end"})
            done += 1
            continue
        if not cache.exists():
            ws = max(0.0, t - WINDOW_HALF)
            we = min(total, t + WINDOW_HALF)
            if we - ws < 10.0:
                we = min(total, ws + 10.0)
            win = score[int(ws * SR):int(we * SR)]
            try:
                with tempfile.TemporaryDirectory() as tmp:
                    src = Path(tmp) / "window.wav"
                    sf.write(src, win, SR, subtype="PCM_24")
                    cap = f"seamless transition, {a['caption'][:220]} flowing into {b['caption'][:220]}"[:512]
                    (y, _), = ace.run(1, task_type="repaint", src_audio=str(src),
                                      repainting_start=round(t - REPAINT_HALF - ws, 3),
                                      repainting_end=round(t + REPAINT_HALF - ws, 3), chunk_mask_mode="explicit",
                                      caption=cap, bpm=int(b["bpm"]), keyscale=job.get("key") or "",
                                      timesignature=job.get("timesig") or "4", duration=round(we - ws, 3),
                                      thinking=False)
                piece = y[int((lo - ws) * SR):int((hi - ws) * SR)]
                if len(piece) < int((hi - lo) * SR) - SR // 10:
                    raise RuntimeError("repaint came back too short")
                sf.write(cache, piece, SR, subtype="PCM_24")
            except Exception as e:                      # keep the plain crossfade
                joins.append({"t": t, "mode": "crossfade", "why": str(e)[:200]})
                done += 1
                continue
        piece, _ = sf.read(cache, dtype="float32", always_2d=True)
        i0 = int(lo * SR)
        m = min(len(piece), len(score) - i0)
        piece = piece[:m]
        nx = int(SPLICE_XF * SR)
        fo, fi = eq_fades(nx)
        mixd = piece.copy()
        mixd[:nx] = score[i0:i0 + nx] * fo + piece[:nx] * fi
        mixd[m - nx:] = score[i0 + m - nx:i0 + m] * fi + piece[m - nx:] * fo
        score[i0:i0 + m] = mixd
        joins.append({"t": t, "mode": "repaint", "file": cache.name})
        done += 1

    nf = min(len(score), int(1.5 * SR))          # end with the film, not mid-note
    score[len(score) - nf:] *= np.linspace(1.0, 0.0, nf, dtype=np.float32)[:, None]
    peak = float(np.abs(score).max() or 1.0)
    if peak > 0.99:
        score *= 0.99 / peak
    sf.write(out_dir / "score_raw.wav", score, SR, subtype="PCM_24")
    Path(sys.argv[2]).write_text(json.dumps({"cues": state, "score": "score_raw.wav", "joins": joins}, indent=1))
    progress(steps, steps, "Music done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
