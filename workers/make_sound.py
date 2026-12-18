#!/usr/bin/env python3
"""Separate the dialogue (Demucs htdemucs) and generate ambience beds and effects (Stable Audio Open 1.0).

  make_sound.py JOB.json OUT.json
JOB: {"separate": {"src": "original.wav", "out": "dialogue.wav"} | null,
      "items": [{"file", "prompt", "negative", "seconds", "seed", "what"}],
      "sao_dir": cache dir for Stable Audio Open, "steps": 100}
OUT: {"made": [file...], "errors": [{"file", "error"}]}
Prints "PROGRESS <done> <total> <message>". Needs HF_TOKEN with access to stabilityai/stable-audio-open-1.0
(gated: accept its licence on Hugging Face). Demucs weights go to TORCH_HOME.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

SAO = "stabilityai/stable-audio-open-1.0"


def progress(done: int, total: int, msg: str) -> None:
    print(f"PROGRESS {done} {total} {msg}", flush=True)


def clarity(w, sr: int) -> float:
    """How clearly a generated effect contains one sound: its loudest moment well above its quiet floor,
    and not near-silent overall (those come out as blips once levelled)."""
    import numpy as np
    m = w.mean(axis=0)
    hop = int(0.02 * sr)
    n = len(m) // hop
    if n < 5:
        return -1e9
    db = 20 * np.log10(np.sqrt((m[: n * hop].reshape(n, hop) ** 2).mean(axis=1) + 1e-12))
    peak, floor = float(db.max()), float(np.percentile(db, 20))
    busy = float((db > peak - 20).mean())          # share of the clip that is the sound itself
    return (peak - floor) + 2 * min(0.0, peak + 30) + 10 * min(busy, 0.3)


def separate(src: str, out: str) -> None:
    import soundfile as sf
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model
    m = get_model("htdemucs").cuda().eval()
    x, sr = sf.read(src, dtype="float32", always_2d=True)
    if x.shape[1] == 1:
        x = x.repeat(2, axis=1)
    w = torch.from_numpy(x[:, :2].T.copy()).cuda()
    if sr != m.samplerate:
        import torchaudio.functional as AF
        w = AF.resample(w, sr, m.samplerate)
    ref = w.mean(0)
    mu, sd = ref.mean(), ref.std().clamp_min(1e-8)
    with torch.no_grad():
        y = apply_model(m, ((w - mu) / sd)[None], device="cuda", shifts=1, split=True, overlap=0.25)[0]
    voc = (y[m.sources.index("vocals")] * sd + mu).cpu().numpy().T
    sf.write(out, voc, m.samplerate, subtype="FLOAT")
    del m
    torch.cuda.empty_cache()


def main() -> int:
    job = json.loads(Path(sys.argv[1]).read_text())
    out_path = Path(sys.argv[2])
    items = job.get("items") or []
    total = len(items) + (2 if job.get("separate") else 0) + (1 if items else 0)
    done, made, errors = 0, [], []
    if job.get("separate"):
        progress(done, total, "Separating the dialogue...")
        separate(job["separate"]["src"], job["separate"]["out"])
        done += 2
    if items:
        import soundfile as sf
        import torch
        from diffusers import StableAudioPipeline
        progress(done, total, "Loading Stable Audio Open...")
        pipe = StableAudioPipeline.from_pretrained(SAO, torch_dtype=torch.float16, cache_dir=job["sao_dir"],
                                                   token=os.environ.get("HF_TOKEN") or None).to("cuda")
        sr = pipe.vae.sampling_rate
        done += 1
        for it in items:
            progress(done, total, f"Making {it['what'][:60]}")
            try:
                outs = pipe(it["prompt"], negative_prompt=it.get("negative") or None,
                            num_inference_steps=int(job.get("steps", 100)), audio_end_in_s=float(it["seconds"]),
                            num_waveforms_per_prompt=int(it.get("candidates") or 1),
                            generator=torch.Generator("cuda").manual_seed(int(it["seed"]))).audios
                a = max(outs, key=lambda w: clarity(w.float().cpu().numpy(), sr)) if len(outs) > 1 else outs[0]
                Path(it["file"]).parent.mkdir(parents=True, exist_ok=True)
                sf.write(it["file"], a.float().cpu().numpy().T, sr, subtype="FLOAT")
                made.append(it["file"])
            except Exception as e:              # noqa: BLE001 - one bad item should not lose the rest
                errors.append({"file": it["file"], "error": str(e)[:300]})
            done += 1
    out_path.write_text(json.dumps({"made": made, "errors": errors}))
    progress(total, total, "Sound done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
