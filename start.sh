#!/bin/bash
# Score Studio pod start-up: join Tailscale in the background (optional), then run the web app.
#   PORT (8000) · IDLE_MINUTES (15, 0 = never) · IDLE_ACTION (terminate | stop) · STUDIO_USER (project folder)
#   SCORE_DIR (projects, default /workspace/score-studio) · ACE_CHECKPOINTS · QWEN_WEIGHTS · RENDERS_DIR
#   ACE_DIT (acestep-v15-turbo) · ACE_LM (acestep-5Hz-lm-1.7B, empty = no LM)
#   HF_TOKEN (Stable Audio Open is gated: accept its licence on Hugging Face) · TORCH_HOME (Demucs weights)
#   TS_AUTHKEY / TS_HOSTNAME (see /opt/pod-tools/tailscale-up.sh) · SCORE_FAKE=1 (test without models)
set -u
if [ -d /workspace ] && mountpoint -q /workspace 2>/dev/null; then
  export HF_HOME=${HF_HOME:-/workspace/hf}
else
  echo "Note: no /workspace volume: models download again on every new pod and projects are lost when it ends." >&2
  export HF_HOME=${HF_HOME:-/root/hf}
fi
export TORCH_HOME=${TORCH_HOME:-${SCORE_DIR:-/workspace/score-studio}/torch}   # Demucs weights
mkdir -p "$HF_HOME" "$TORCH_HOME" 2>/dev/null
export TS_HOSTNAME=${TS_HOSTNAME:-score-studio}
/opt/pod-tools/tailscale-up.sh &
cd /opt/score-studio
# the app does not need the Tailscale key: keep it out of its environment
exec env -u TS_AUTHKEY python -m uvicorn app.server:app --host 0.0.0.0 --port "${PORT:-8000}" \
  --timeout-keep-alive 75 --no-access-log
