#!/usr/bin/env python3
"""
24h Continuous Feed Generation Studio (sdxl-feed.service on :18090).
Thin entry point wiring feed_studio submodules; zero external pip dependencies (Python 3.10+ stdlib).
"""
import atexit
import os
import signal
import threading
from http.server import ThreadingHTTPServer

from feed_studio import api, archiver, critic, sr_worker, state, story_engine, workers


def main():
    state.init_store()
    story_engine.init_story_store()

    def _close_db():
        if state.items_db is not None:
            state.items_db.close()

    atexit.register(_close_db)

    def _on_term(signum, frame):
        try:
            _close_db()
        finally:
            os._exit(0)

    signal.signal(signal.SIGTERM, _on_term)

    # Clean up stale temp tars left by any interrupted previous run
    try:
        for fn in os.listdir(state.SHARDS_TMP_DIR):
            if fn.endswith(".tar"):
                try:
                    os.remove(os.path.join(state.SHARDS_TMP_DIR, fn))
                except Exception:
                    pass
    except Exception:
        pass

    cfg = state.load_config()
    threading.Thread(target=archiver.archiver_loop, daemon=True).start()
    threading.Thread(target=critic.critic_loop, daemon=True).start()
    threading.Thread(target=sr_worker.sr_worker_loop, daemon=True).start()
    threading.Thread(target=story_engine.story_worker_loop, daemon=True).start()
    if cfg["worker"].get("running", False):
        workers.start_workers()

    print(f"[sdxl-feed] listening on {state.LISTEN_HOST}:{state.LISTEN_PORT} | SDXL_API={state.SDXL_API}", flush=True)
    srv = ThreadingHTTPServer((state.LISTEN_HOST, state.LISTEN_PORT), api.FeedHandler)
    srv.serve_forever()


if __name__ == "__main__":
    main()
