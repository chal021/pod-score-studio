# Score Studio: music, sound design and voices for your films (Qwen2.5-VL-7B watches, ACE-Step 1.5 composes,
# Demucs + Stable Audio Open design the sound, IndexTTS-2 speaks the script's lines) for Runpod.
# COPY-only on top of the official PyTorch image, so it builds on the Jetson (arm64) without emulation:
# ./build.sh vendors the x86_64 Python wheels into build/deps, checks out ACE-Step at a pinned commit
# into build/acestep and fetches Tailscale first. ffmpeg/ffprobe are static builds copied from an image.
# Base pinned by digest: pytorch/pytorch:2.11.0-cuda12.8-cudnn9-runtime (Python 3.12, CUDA 12.8,
# torch + torchaudio + torchvision: Ampere, Ada, Hopper and Blackwell GPUs).
FROM mwader/static-ffmpeg:9.1@sha256:dd09509d8c2152bfa601c8c20e3dd166bde906d37951b9f7e8bbd922267f5ac9 AS ffmpeg

FROM pytorch/pytorch:2.11.0-cuda12.8-cudnn9-runtime@sha256:eee11b3b3872a8c838e35ef48f08b2d5def2080902c7f666831310ca1a0ef2be
LABEL org.opencontainers.image.title="score-studio" \
      org.opencontainers.image.description="Film score studio: Qwen2.5-VL-7B watches a video and writes a cue sheet, ACE-Step 1.5 composes each cue and blends the joins, mixed under the video's sound. Web app on port 8000."
COPY --from=ffmpeg /ffmpeg /ffprobe /usr/local/bin/
COPY build/deps /opt/deps
COPY build/acestep /opt/acestep
COPY build/deps-tts /opt/deps-tts
COPY build/index-tts /opt/index-tts
COPY build/tailscale/tailscale build/tailscale/tailscaled /usr/local/bin/
COPY --chmod=755 pod-tools /opt/pod-tools
COPY --chmod=755 start.sh /usr/local/bin/start.sh
COPY app /opt/score-studio/app
COPY workers /opt/score-studio/workers
ENV PYTHONPATH=/opt/deps:/opt/acestep \
    WORKER_PYTHONPATH=/opt/deps:/opt/acestep \
    TTS_PYTHONPATH=/opt/deps-tts:/opt/index-tts \
    PYTHONUNBUFFERED=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    TOKENIZERS_PARALLELISM=false \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
EXPOSE 8000
ENTRYPOINT ["/usr/local/bin/start.sh"]
