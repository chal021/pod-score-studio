# Score Studio (Runpod pod)

Music for your films. Pick a Render Studio render from the network volume, upload a render's .zip (it then works exactly like a
picked render), or upload a video:

1. **Watch.** Qwen2.5-VL-7B looks at the film section by section, about one frame a second. Sections are the
   render's shots (exact lengths from the shot clips, with each shot's prompt as context), or scene cuts for
   other videos, 3–20 s each. For each section it notes what happens, the mood, the intensity (1–10), the pace
   and sudden "hit" moments. Then it plans the **cues**: where the music's mood changes, one style, instruments,
   key and tempo for the whole score.
2. **Compose.** ACE-Step 1.5 composes each cue at its exact length, 2 takes by default.
   - **Quality** (per project): **Fast** = 2B turbo + 1.7B planner; **High** (default) = XL 4B turbo + 4B planner;
     **Best** = XL 4B sft at 50 steps + 4B planner. The XL models and the 4B planner download to the volume the first
     time they're used (about 46 GB in all).
   - **Early endings:** ACE-Step often ends a piece early and leaves silence. That silence is continued with a
     repaint; a take that still ends early is marked ⚠.
   - **Joins:** each **blend** join is smoothed with ACE-Step's repaint, which regenerates ±4 s around it so one
     cue flows into the next. A **cut** join is a quick change.
3. **Mix.** The score is normalized to −18 LUFS. Then either:
   - the music goes **under** the video's own sound, ducking when that sound is loud;
   - or it **replaces** the sound.

4. **Sound design** (on by default). Demucs separates MiniMax's dialogue from its other sound. Qwen notes each shot's
   background sound and the sounds things on screen make, and Stable Audio Open 1.0 makes the **ambience beds**
   (neighbouring shots that sound alike share one, with crossfades) and the **effects**. The mix is the dialogue,
   ambience, effects and music; the music, and more lightly the ambience, duck under the dialogue. Every bed and
   effect can be edited, regenerated, moved or switched off, and you can add effects at the playhead.
5. **Voices** (renders only, on by default). The script's `<d>[Language] words</d>` lines are spoken again by
   IndexTTS-2, which replaces MiniMax's often garbled speech.
   - **Lines:** each line's speaker is the character named before it ("Elara (S1) says to her friends:"), and the
     words around it ("his voice barely above a whisper") steer the delivery.
   - **Voices:** each character keeps one voice for the whole film: their Render Studio voice slot (an Audios/
     reference whose `voice_for_subject` names them), else a clip of their own lines in the video, or one you upload.
   - **Timing:** each line goes into the window where MiniMax's people talk in that shot, stretched or squeezed
     0.8-1.25x to fit. A line that still runs longer than its window is flagged.

**On the page:**
- watch the result with a colored cue timeline (white lines are hit points);
- change a cue's mood, intensity, BPM, join or text and compose just that cue again;
- pick another take;
- change the style, instruments or key and compose everything again;
- remix the level without the GPU.

**Downloads:**
- the final MP4;
- the score WAV;
- the cue sheet;
- a zip with everything, including each cue's WAV.

Licences: Qwen2.5-VL-7B is Apache 2.0, ACE-Step 1.5 and Demucs are MIT, Stable Audio Open 1.0 is under the Stability
AI Community Licence (gated on Hugging Face: the account behind `HF_TOKEN` must accept it), and IndexTTS-2's code is
Apache 2.0 while its weights have bilibili's own model licence. The project is experimental; check the licences again before any commercial use.

## Runpod template `ScoreStudio` (b340ozaoj1, private)

| Field | Value |
|---|---|
| Container image | `chal021/score-studio:<VERSION>` (public on Docker Hub) |
| HTTP port | `8000` |
| Container disk | 40 GB |
| Network volume | ComfyStorage at `/workspace` (EU-RO-1) |
| GPU | 24 GB or more (Qwen2.5-VL-7B in bf16 is ~17 GB; the two models run one after the other) |

It's started from the Pods page (broker job `score-studio`, spec gpu-24). The broker sets `STUDIO_USER` to your door login.

**Environment:**
- `IDLE_MINUTES` (15): minutes idle before the pod shuts itself down.
- `IDLE_ACTION` (terminate).
- `TS_AUTHKEY` = `{{ RUNPOD_SECRET_ts_authkey }}` and `TS_HOSTNAME` = `score-studio`: for `ssh root@score-studio` from the Jetson.

**Optional variables:**
- `ACE_QUALITY` (`high`): default level for new projects (`fast`, `high`, `best`);
- `ACE_DIT`, `ACE_LM`: force a music model / planner for every level (`ACE_LM` empty = no planner);
- `SCORE_DIR`, `ACE_CHECKPOINTS`, `QWEN_WEIGHTS`, `RENDERS_DIR`;
- `SCORE_FAKE=1`: stand-in models, for testing without a GPU.

**What's stored where** (on the volume):
- **Qwen weights:** `/workspace/models/qwen2_5_vl` (shared with Render Studio's shot describer).
- **ACE-Step weights:** `/workspace/score-studio/ace/checkpoints` (about 9.5 GB). Both download once when the pod starts.
- **Projects:** `/workspace/score-studio/users/<login>/<id>/`. They survive the pod.
- **Renders:** read from `/workspace/renders/*/*.zip`. An uploaded render zip is kept in its project as `render.zip`
  (voices read the lines and voice slots from it again).
- **Stable Audio Open:** `/workspace/score-studio/sao`. **Demucs:** `/workspace/score-studio/torch`.
- **IndexTTS-2 weights:** `/workspace/models/index-tts/checkpoints_2` (shared with MiniMax Studio, about 11 GB), plus
  its helper models in `/workspace/hf`.

**Speed** (RTX PRO 4500, a 60 s render):
- watching takes about 1 minute;
- loading ACE-Step takes about 1 minute;
- each cue takes 10–20 s.
- The whole job took about 3 minutes.

## Build (on the Jetson, no emulation)

`./build.sh` does four things:
- vendors `requirements.lock` (x86_64 wheels) into `build/deps`;
- vendors `requirements-tts.lock` into `build/deps-tts`: IndexTTS-2's own packages, used only by the Voices worker
  (it pins an older transformers). Six source-only, pure-Python packages are built into wheels first;
- checks out IndexTTS-2 at a pinned commit into `build/index-tts`;
- checks out ACE-Step at the pinned commit into `build/acestep`;
- fetches Tailscale;
- builds and pushes `chal021/score-studio:$(cat VERSION)`.

ffmpeg and ffprobe are static builds copied from `mwader/static-ffmpeg`. The lock was resolved on a pod
against the base image's torch 2.11.0. Change `requirements.in`, re-resolve on a pod, then update the lock.

**Local test without a GPU:**
```
docker run -p 8090:8000 -v $PWD:/opt/ss -w /opt/ss -e SCORE_FAKE=1 -e SCORE_DIR=/tmp/ss <python image with ffmpeg + fastapi> \
  python -m uvicorn app.server:app --host 0.0.0.0 --port 8000
```

## Next stages (planned)

- Synced foley (MMAudio) for effects that follow the motion exactly.
- Lip sync for the new voices.
