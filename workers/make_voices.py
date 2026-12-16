#!/usr/bin/env python3
"""Speak dialogue lines with IndexTTS-2, each in a voice cloned from a reference clip.

  make_voices.py JOB.json OUT.json
JOB: {"model_dir": IndexTTS-2 checkpoints_2, "items": [{"file", "ref", "text", "emo", "seed", "what"}]}
OUT: {"made": [file...], "errors": [{"file", "error"}]}
Runs with IndexTTS-2's own packages (TTS_PYTHONPATH: /opt/deps-tts:/opt/index-tts), not the app's: it pins an
older transformers. "emo" (the delivery written around the line, e.g. "his voice barely above a whisper") steers
the emotion through IndexTTS-2's text-to-emotion model; without it the line itself does.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def progress(done: int, total: int, msg: str) -> None:
    print(f"PROGRESS {done} {total} {msg}", flush=True)


def main() -> int:
    job = json.loads(Path(sys.argv[1]).read_text())
    out_path = Path(sys.argv[2])
    items = job.get("items") or []
    total = len(items) + 1
    made, errors = [], []
    progress(0, total, "Loading IndexTTS-2...")
    import soundfile as sf
    import torch
    from indextts.infer_v2 import IndexTTS2
    md = job["model_dir"]
    tts = IndexTTS2(cfg_path=f"{md}/config.yaml", model_dir=md, use_fp16=True, use_cuda_kernel=False,
                    use_deepspeed=False)
    for k, it in enumerate(items):
        progress(k + 1, total, f"Speaking {it['what'][:60]}")
        try:
            torch.manual_seed(int(it["seed"]))
            emo = (it.get("emo") or "").strip()
            sr, wav = tts.infer(spk_audio_prompt=it["ref"], text=it["text"], output_path=None,
                                use_emo_text=True, emo_text=f"{emo}. {it['text']}" if emo else None,
                                emo_alpha=0.6, use_random=False, verbose=False)
            Path(it["file"]).parent.mkdir(parents=True, exist_ok=True)
            sf.write(it["file"], wav, sr)
            made.append(it["file"])
        except Exception as e:                  # noqa: BLE001 - one bad line should not lose the rest
            errors.append({"file": it["file"], "error": str(e)[:300]})
    out_path.write_text(json.dumps({"made": made, "errors": errors}))
    progress(total, total, "Voices done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
