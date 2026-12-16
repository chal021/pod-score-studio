#!/bin/bash
# Build and push chal021/score-studio for linux/amd64 from the Jetson (no emulation: the Dockerfile only COPYs).
#   ./build.sh            build + push chal021/score-studio:$VERSION
#   ./build.sh --no-push  build only (into the buildx cache)
set -euo pipefail
cd "$(dirname "$0")"
VERSION=$(cat VERSION)
IMAGE=chal021/score-studio
TS_VERSION=1.106.3
ACE_REPO=https://github.com/ACE-Step/ACE-Step-1.5.git
ACE_COMMIT=2e59c9d00d62c86ddb3d3b779203a20663f001f7   # ACE-Step 1.5 main on 2026-12-14

# 1. Python wheels for x86_64 / CPython 3.12 (torch, torchaudio, torchvision come from the base image)
if [ ! -f build/deps/.lock ] || ! cmp -s requirements.lock build/deps/.lock; then
  rm -rf build/deps && mkdir -p build/deps
  pip install --quiet --no-deps --target build/deps --only-binary=:all: --python-version 3.12 \
    --implementation cp --abi cp312 --platform manylinux2014_x86_64 --platform manylinux_2_28_x86_64 \
    --platform manylinux_2_17_x86_64 --platform manylinux_2_34_x86_64 --platform any -r requirements.lock
  rm -rf build/deps/bin
  cp requirements.lock build/deps/.lock
fi

# 2. ACE-Step 1.5 source (MIT) at a pinned commit: only the acestep package and the licence
if [ ! -f build/acestep/.commit ] || [ "$(cat build/acestep/.commit)" != "$ACE_COMMIT" ]; then
  rm -rf build/acestep build/acestep-src && mkdir -p build/acestep
  git clone --quiet --filter=blob:none "$ACE_REPO" build/acestep-src
  git -C build/acestep-src checkout --quiet "$ACE_COMMIT"
  cp -r build/acestep-src/acestep build/acestep-src/LICENSE build/acestep/
  find build/acestep -name "__pycache__" -prune -exec rm -rf {} +
  echo "$ACE_COMMIT" > build/acestep/.commit
  rm -rf build/acestep-src
fi

# 3. Tailscale static binaries (checksum checked)
if [ ! -x build/tailscale/tailscaled ]; then
  mkdir -p build/tailscale && cd build/tailscale
  tgz=tailscale_${TS_VERSION}_amd64.tgz
  curl -fsSLO "https://pkgs.tailscale.com/stable/$tgz"
  echo "$(curl -fsSL "https://pkgs.tailscale.com/stable/$tgz.sha256")  $tgz" | sha256sum -c -
  tar xzf "$tgz" --strip-components=1 "tailscale_${TS_VERSION}_amd64/tailscale" "tailscale_${TS_VERSION}_amd64/tailscaled"
  rm "$tgz"
  cd ../..
fi

# 4. Image
push=--push; [ "${1:-}" = "--no-push" ] && push=""
docker buildx build --builder capped --platform linux/amd64 --provenance=false $push \
  -t "$IMAGE:$VERSION" -t "$IMAGE:latest" .
echo "Built $IMAGE:$VERSION${push:+ and pushed}"
