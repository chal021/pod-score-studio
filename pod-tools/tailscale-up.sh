#!/bin/bash
# Join the tailnet so the Jetson (and the user's devices) can reach this pod over Tailscale SSH.
# Pods have no TUN device or systemd, so tailscaled runs in userspace-networking mode with state in
# memory: with an *ephemeral* auth key the node disappears from the tailnet when the pod ends.
#   TS_AUTHKEY   auth key (reusable + ephemeral + pre-approved, tagged tag:pod). Unset = skip.
#   TS_HOSTNAME  name in the tailnet (default: poster-studio)
# Never blocks or fails the pod: any problem is logged to /var/log/tailscale-up.log.
set -u
exec >>/var/log/tailscale-up.log 2>&1
if [ -z "${TS_AUTHKEY:-}" ]; then
  echo "$(date) TS_AUTHKEY not set: not joining Tailscale"
  exit 0
fi
mkdir -p /var/run/tailscale /var/lib/tailscale
# --statedir is needed for Tailscale SSH: without it there is no place for the SSH host keys and SSH is
# silently off ("no var root for ssh keys"). The login itself stays in memory (--state=mem:, ephemeral node).
tailscaled --tun=userspace-networking --state=mem: --statedir=/var/lib/tailscale \
  --socket=/var/run/tailscale/tailscaled.sock \
  >>/var/log/tailscaled.log 2>&1 &
for _ in $(seq 1 40); do [ -S /var/run/tailscale/tailscaled.sock ] && break; sleep 0.5; done
if timeout 90 tailscale up --authkey="$TS_AUTHKEY" --hostname="${TS_HOSTNAME:-poster-studio}" \
     --ssh --accept-dns=false; then
  echo "$(date) joined tailnet as $(tailscale status --self --json 2>/dev/null | grep -m1 -o '"DNSName": *"[^"]*"')"
else
  echo "$(date) tailscale up failed (pod keeps running without it)"
fi
