"""Idle self-terminate: after IDLE_MINUTES with no user activity and no running job, the pod deletes
itself through the Runpod API, so it stops costing money. Projects live on the network volume and
survive. IDLE_MINUTES=0 turns this off. IDLE_ACTION=stop stops instead of deleting.

Runpod injects RUNPOD_POD_ID and a pod-scoped RUNPOD_API_KEY into every pod.
IDLE_DRY_RUN=1 logs what would happen without calling Runpod (for testing).
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
import urllib.error
import urllib.request
from typing import Callable

log = logging.getLogger("idle")

MINUTES = float(os.environ.get("IDLE_MINUTES", "15") or 0)
ACTION = os.environ.get("IDLE_ACTION", "terminate")
DRY = os.environ.get("IDLE_DRY_RUN") == "1"
API = os.environ.get("RUNPOD_REST_URL", "https://api.runpod.io/v2")

_last = time.time()
_state = {"action_taken": None}


def touch() -> None:
    global _last
    _last = time.time()


def info() -> dict:
    if MINUTES <= 0:
        return {"enabled": False}
    left = MINUTES * 60 - (time.time() - _last)
    return {"enabled": True, "minutes": MINUTES, "seconds_left": max(0, int(left)), "action": ACTION,
            "done": _state["action_taken"]}


def start(is_busy: Callable[[], bool]) -> None:
    if MINUTES <= 0:
        log.info("idle shutdown is off (IDLE_MINUTES=0)")
        return
    threading.Thread(target=_loop, args=(is_busy,), daemon=True, name="idle").start()
    log.info("idle shutdown: %s after %.0f idle minutes", ACTION, MINUTES)


def _loop(is_busy: Callable[[], bool]) -> None:
    while True:
        time.sleep(20)
        if is_busy():
            touch()                      # a running job counts as activity
            continue
        if time.time() - _last < MINUTES * 60 or _state["action_taken"]:
            continue
        _shutdown()


def _call(method: str, path: str) -> int:
    key = os.environ.get("RUNPOD_API_KEY", "")
    req = urllib.request.Request(f"{API}{path}", method=method,
                                 headers={"Authorization": f"Bearer {key}", "User-Agent": "curl/8",
                                          "Content-Type": "application/json"},
                                 data=b"{}" if method == "POST" else None)
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status
    except urllib.error.HTTPError as e:
        log.warning("Runpod %s %s -> %s %s", method, path, e.code, e.read()[:200])
        return e.code


def _shutdown() -> None:
    pod = os.environ.get("RUNPOD_POD_ID")
    log.warning("idle for %.0f minutes: %s pod %s%s", MINUTES, ACTION, pod, " (dry run)" if DRY else "")
    if DRY or not pod or not os.environ.get("RUNPOD_API_KEY"):
        _state["action_taken"] = "dry-run" if DRY else "no-runpod-env"
        return
    if ACTION == "terminate":
        code = _call("DELETE", f"/pods/{pod}")
        if code < 300:
            _state["action_taken"] = "terminated"
            return
        log.warning("terminate refused (%s); stopping instead", code)
    code = _call("POST", f"/pods/{pod}/stop")
    _state["action_taken"] = "stopped" if code < 300 else f"failed ({code})"
    if code >= 300:
        # try again later rather than give up silently
        time.sleep(300)
        _state["action_taken"] = None
    log.info("idle action result: %s", json.dumps(_state))
