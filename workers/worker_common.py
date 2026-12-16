"""Shared bits of the model workers (moss, ace, tts, quality).

A worker is a localhost-only FastAPI app that loads its model on the first request, renders one job at a
time (a lock: one GPU) and writes float WAVs into the out_dir the gateway gives it. After IDLE_S seconds
without work it exits the process, so the Spark's memory is really freed; Docker's restart policy starts it again, unloaded,
and the next request reloads the model.

control(app, idle) adds the endpoints the gateway uses to keep jobs alive:
  GET  /control/status  -> {"busy", "loaded", "idleS", "pid"}
  POST /control/restart -> exit the process (Docker restarts it): a clean CUDA state after an error or a hang,
                           or memory back for another model. Answered from the event loop, so it works even
                           while a render thread is stuck.
"""
from __future__ import annotations

import os
import threading
import time

IDLE_S = float(os.environ.get("AUDIO_MCP_IDLE_S", "1800"))  # 0 = never unload


class Idle:
    def __init__(self):
        self.last = time.time()
        self.loaded = False
        self.busy = threading.Lock()  # one render at a time
        threading.Thread(target=self._watch, daemon=True).start()

    def touch(self) -> None:
        self.last = time.time()

    def _watch(self) -> None:
        while True:
            time.sleep(30)
            if IDLE_S and self.loaded and not self.busy.locked() and time.time() - self.last > IDLE_S:
                print(f"idle {IDLE_S:.0f}s: exiting to free GPU memory (Docker restarts the worker unloaded)",
                      flush=True)
                os._exit(0)


def control(app, idle: Idle) -> None:
    @app.get("/control/status")
    async def status():
        return {"busy": idle.busy.locked(), "loaded": idle.loaded, "idleS": round(time.time() - idle.last),
                "pid": os.getpid()}

    @app.post("/control/restart")
    async def restart():
        print("restart requested by the gateway", flush=True)
        threading.Timer(0.3, lambda: os._exit(0)).start()
        return {"restarting": True}
