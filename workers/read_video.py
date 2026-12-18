#!/usr/bin/env python3
"""Watch the video with Qwen2.5-VL-7B-Instruct and write what the music should do.

  read_video.py JOB.json OUT.json
JOB: {"video", "sections": [{"index","start","end","script"}], "note", "weights_dir", "frames_dir",
      "fps": 1.0, "max_frames": 14, "context": "film-level text (style line etc.)"}
OUT: {"reads": [{"index", "summary", "mood", "intensity", "pace", "hits": [{"t","what","strength"}],
                 "ambience", "sounds": [{"t","what","seconds"}]}],   (mode "sound": only index/ambience/sounds, no plan)
      "plan": {"style","instruments","key","bpm","cues":[...]}}
Prints "PROGRESS <done> <total> <message>" lines. Runs as its own process, so the GPU memory is freed
when it exits (ACE-Step runs after it).
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import media  # noqa: E402

MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"

SECTION_PROMPT = """You are a film composer's assistant, spotting a film for its music score.
These frames are from {start:.1f}s to {end:.1f}s of a {total:.0f}-second film; each frame is labeled with its time.
{context}{before}{script}{note}
Look at what happens and how it feels. Answer with ONLY a JSON object, no other text:
{{"summary": "1-2 sentences: what happens in this part",
 "mood": "2-5 words for the emotion the music should carry (e.g. quiet dread, playful wonder, triumphant)",
 "intensity": 1-10 (1 = still and calm, 10 = the most intense moment of a film),
 "pace": "still" | "slow" | "moderate" | "fast" | "frantic",
 "hits": [{{"t": seconds (film time), "what": "a sudden moment the music should mark: an impact, a reveal, a door bursting open, a kiss", "strength": 1-10}}],
 "ambience": "what this place itself sounds like, judged from what you see in these frames (setting, weather, fire, water, crowd, traffic, machines): 4-12 words a sound library would use, naming things that make a sound (not light or colour)",
 "sounds": [{{"t": the time label of the frame where it happens, "what": "one sound a thing on screen makes at that moment, not a background sound from the ambience (an action, a step, an object handled or set down, cloth, an animal, a vehicle, fire flaring, water splashing): 3-8 words a sound library would use", "seconds": how long it lasts, 1-6}}]}}
Use an empty list for hits when nothing sudden happens. For sounds, look at what moves or is touched in each frame: most
shots have 1-4 such sounds (e.g. {{"t": 3.5, "what": "ceramic mug set down on a wooden table", "seconds": 1}}); steps, hands
and objects go in sounds, not in ambience. Never list speech, voices or music. Judge the feeling from faces, movement,
light and color."""

SOUND_PROMPT = """You are a film sound designer, spotting a film for its sound effects.
These frames are from {start:.1f}s to {end:.1f}s of a {total:.0f}-second film; each frame is labeled with its time.
{context}{before}{script}
Listen with your eyes: look at what moves or is touched in each frame, and what the place is. Answer with ONLY a JSON
object, no other text:
{{"ambience": "what this place itself sounds like, judged from what you see in these frames (setting, weather, fire, water, crowd, traffic, machines): 4-12 words a sound library would use, naming things that make a sound (not light or colour)",
 "sounds": [{{"t": the time label of the frame where it happens, "what": "one sound a thing on screen makes at that moment, not a background sound from the ambience (an action, a step, an object handled or set down, cloth, an animal, a vehicle, fire flaring, water splashing): 3-8 words a sound library would use", "seconds": how long it lasts, 1-6}}]}}
An example of the format, from a different film (a kitchen scene):
{{"ambience": "quiet kitchen, refrigerator hum, rain on the window",
 "sounds": [{{"t": 3.5, "what": "ceramic mug set down on a wooden table", "seconds": 1}},
            {{"t": 6.5, "what": "chair scrapes on a tile floor", "seconds": 2}},
            {{"t": 9.5, "what": "cat jumps onto a counter", "seconds": 1}}]}}
When the script says what we hear (people talking in a crowded room, a storm outside, a door), use it.
Most shots have 1-4 such sounds; use an empty list only if nothing on screen moves. Steps, hands and objects in the
sounds, not in the ambience. Never list speech, voices or music."""

PLAN_PROMPT = """You are a film composer. Plan the music score for a {total:.0f}-second film from these notes about each part:
{reads}
{note}
Group neighbouring parts into musical cues: one cue lasts while the feeling stays the same, and a new cue starts
where the mood or energy clearly changes (usually 15-60 seconds each). Every part belongs to exactly one cue, in order.
Answer with ONLY a JSON object, no other text:
{{"style": "the score's overall style in a few words (e.g. dark orchestral fantasy, warm acoustic folk, tense synth thriller)",
 "instruments": "the core instruments used through the whole score",
 "key": "one musical key for the whole score, e.g. D minor",
 "bpm": a base tempo for the score,
 "cues": [{{"sections": [part numbers in this cue], "mood": "2-5 words", "intensity": 1-10, "bpm": tempo,
           "description": "one sentence: what the music does in this cue (e.g. low strings pulse and slowly build toward a brass swell)",
           "transition": "blend" (music flows into this cue) or "cut" (a sudden change, e.g. at a shock)}}]}}"""


def progress(done: int, total: int, msg: str) -> None:
    print(f"PROGRESS {done} {total} {msg}", flush=True)


def first_json(text: str):
    text = re.sub(r"```(?:json)?", "", text)
    start = text.find("{")
    while start >= 0:
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:i + 1])
                    except json.JSONDecodeError:
                        break
        start = text.find("{", start + 1)
    return None


class Qwen:
    def __init__(self, weights_dir: str):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        self.torch = torch
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            MODEL, cache_dir=weights_dir, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
        ).to("cuda").eval()
        self.proc = AutoProcessor.from_pretrained(MODEL, cache_dir=weights_dir,
                                                  min_pixels=128 * 28 * 28, max_pixels=320 * 28 * 28)

    def ask(self, content: list, images: list, max_new_tokens: int = 400) -> str:
        msgs = [{"role": "user", "content": content}]
        chat = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = self.proc(text=[chat], images=images or None, return_tensors="pt").to("cuda")
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return self.proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]


NOT_SFX = re.compile(r"\b(talk\w*|chat\w*|speak\w*|speech|voices?|convers\w*|whisper\w*|laugh\w*|sing\w*|song|music\w*|melod\w*)\b", re.I)


def clean_ambience(text: str) -> str:
    """Drop the comma-separated phrases about people talking or music (the dialogue and score are separate)."""
    return ", ".join(x.strip() for x in str(text or "").split(",") if x.strip() and not NOT_SFX.search(x))[:160]


def _num(v, default: float | None = None) -> float:
    if isinstance(v, (int, float)):
        return float(v)
    m = re.search(r"-?\d+(?:\.\d+)?", str(v or ""))
    if not m:
        if default is not None:
            return default
        raise ValueError(v)
    return float(m.group())


def parse_sounds(d: dict, sec: dict) -> tuple[str, list[dict]]:
    out = []
    for x in d.get("sounds") or []:
        try:
            t = _num(x.get("t"))                    # Qwen writes 4.6, "4.6" or "4.6s" (the frame labels say "t=4.6s")
            secs = max(0.5, min(8.0, _num(x.get("seconds"), 2.0) or 2.0))
        except (TypeError, ValueError, AttributeError):
            continue
        what = str(x.get("what", "")).strip()[:100]
        if what and not NOT_SFX.search(what) and sec["start"] - 0.5 <= t <= sec["end"] + 0.5:
            out.append({"t": round(max(sec["start"], t), 2), "what": what, "seconds": round(secs, 1)})
    return clean_ambience(d.get("ambience")), out[:6]


def read_section(q: Qwen, job: dict, sec: dict, before: str, total: float) -> dict:
    from PIL import Image
    span = sec["end"] - sec["start"]
    n = max(2, min(job.get("max_frames", 14), round(span * job.get("fps", 1.0))))
    frames = media.frames(Path(job["video"]), sec["start"], sec["end"], n,
                          Path(job["frames_dir"]) / f"s{sec['index']:03d}")
    text = (SOUND_PROMPT if job.get("mode") == "sound" else SECTION_PROMPT).format(
        start=sec["start"], end=sec["end"], total=total,
        context=(f"About the film: {job['context']}\n" if job.get("context") else ""),
        before=(f"Just before this part: {before}\n" if before else ""),
        script=(f"What the script says happens here: {sec['script'][:1200]}\n" if sec.get("script") else ""),
        note=(f"The director's note: {job['note']}\n" if job.get("note") else ""))
    content, images = [], []
    for t, f in frames:
        content += [{"type": "text", "text": f"t={t:.1f}s:"}, {"type": "image"}]
        images.append(Image.open(f).convert("RGB"))
    content.append({"type": "text", "text": text})
    if job.get("mode") == "sound":
        for attempt in range(2):
            raw = q.ask(content, images, max_new_tokens=400)
            print(f"RAW sound {sec['index']}: {' '.join(raw.split())[:600]}", flush=True)
            d = first_json(raw)
            if isinstance(d, dict) and ("ambience" in d or "sounds" in d):
                break
        else:
            d = {}
        amb, sounds = parse_sounds(d if isinstance(d, dict) else {}, sec)
        return {"index": sec["index"], "ambience": amb, "sounds": sounds}
    for attempt in range(2):
        d = first_json(q.ask(content, images, max_new_tokens=700))
        if isinstance(d, dict) and d.get("summary"):
            break
    else:
        d = {"summary": "", "mood": "", "intensity": 5, "pace": "moderate", "hits": []}
    amb, sounds = parse_sounds(d, sec)
    hits = []
    for h in d.get("hits") or []:
        try:
            t = _num(h.get("t"))
        except (TypeError, ValueError, AttributeError):
            continue
        if sec["start"] - 0.5 <= t <= sec["end"] + 0.5:
            hits.append({"t": round(t, 2), "what": str(h.get("what", ""))[:120],
                         "strength": max(1, min(10, int(h.get("strength") or 5)))})
    try:
        intensity = max(1, min(10, int(round(float(d.get("intensity", 5))))))
    except (TypeError, ValueError):
        intensity = 5
    return {"index": sec["index"], "start": sec["start"], "end": sec["end"],
            "summary": str(d.get("summary", ""))[:400], "mood": str(d.get("mood", ""))[:60],
            "intensity": intensity, "pace": str(d.get("pace", "moderate"))[:12], "hits": hits,
            "ambience": amb, "sounds": sounds}


def plan(q: Qwen, reads: list[dict], note: str, total: float) -> dict:
    lines = "\n".join(f"part {r['index']} ({r['start']:.0f}-{r['end']:.0f}s): {r['summary']} | mood: {r['mood']} | "
                      f"intensity {r['intensity']} | pace {r['pace']}"
                      + (" | hits: " + "; ".join(f"{h['t']:.0f}s {h['what']}" for h in r["hits"]) if r["hits"] else "")
                      for r in reads)
    text = PLAN_PROMPT.format(total=total, reads=lines, note=(f"The director's note: {note}" if note else ""))
    for attempt in range(3):
        d = first_json(q.ask([{"type": "text", "text": text}], [], max_new_tokens=1600))
        if isinstance(d, dict) and isinstance(d.get("cues"), list) and d["cues"]:
            return d
    return {"style": "", "instruments": "", "key": "", "bpm": 90, "cues": []}


def main() -> int:
    job = json.loads(Path(sys.argv[1]).read_text())
    out_path = Path(sys.argv[2])
    secs = job["sections"]
    total = secs[-1]["end"] if secs else 0
    progress(0, len(secs) + 1, "Loading Qwen2.5-VL...")
    q = Qwen(job["weights_dir"])
    reads, before = [], ""
    for k, sec in enumerate(secs):
        progress(k, len(secs) + 1, f"Watching {sec['start']:.0f}-{sec['end']:.0f}s ({k + 1}/{len(secs)})")
        r = read_section(q, job, sec, before, total)
        reads.append(r)
        before = r.get("summary") or r.get("ambience", "")
        out_path.with_suffix(".partial.json").write_text(json.dumps({"reads": reads}))
    if job.get("mode") == "sound":
        out_path.write_text(json.dumps({"reads": reads}, indent=1))
        progress(len(secs) + 1, len(secs) + 1, "Spotting done")
        return 0
    progress(len(secs), len(secs) + 1, "Planning the cues...")
    p = plan(q, reads, job.get("note", ""), total)
    out_path.write_text(json.dumps({"reads": reads, "plan": p}, indent=1))
    progress(len(secs) + 1, len(secs) + 1, "Read done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
