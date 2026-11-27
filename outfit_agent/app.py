"""Local web app for the outfit shopping agent.

Run:  python -m outfit_agent.app   then open http://localhost:5000
"""

from __future__ import annotations

import pathlib
import threading
import uuid

import anthropic
from flask import Flask, jsonify, request, send_from_directory

from .agent import AgentError, ShoppingRequest, run_agent

STATIC_DIR = pathlib.Path(__file__).parent / "static"
ALLOWED_EXT = {".jpg", ".jpeg", ".png", ".webp", ".gif"}
MAX_PHOTOS = 6

app = Flask(__name__, static_folder=str(STATIC_DIR))
app.config["MAX_CONTENT_LENGTH"] = 60 * 1024 * 1024

# In-memory job store. Fine for a single-user local app.
JOBS: dict[str, dict] = {}
JOBS_LOCK = threading.Lock()


def _update(job_id: str, **fields) -> None:
    with JOBS_LOCK:
        JOBS[job_id].update(fields)


def _log(job_id: str, line: str) -> None:
    with JOBS_LOCK:
        JOBS[job_id]["log"].append(line)


def _worker(job_id: str, req: ShoppingRequest) -> None:
    try:
        results = run_agent(req, on_progress=lambda line: _log(job_id, line))
        _update(job_id, status="done", results=results.model_dump())
    except AgentError as exc:
        _update(job_id, status="error", error=str(exc))
    except anthropic.AuthenticationError:
        _update(job_id, status="error", error="No valid Anthropic API key. Set ANTHROPIC_API_KEY and restart.")
    except anthropic.RateLimitError:
        _update(job_id, status="error", error="Rate limited by the API. Wait a minute and try again.")
    except anthropic.APIStatusError as exc:
        _update(job_id, status="error", error=f"API error {exc.status_code}: {exc.message}")
    except anthropic.APIConnectionError:
        _update(job_id, status="error", error="Could not reach the Anthropic API. Check your connection.")


@app.get("/")
def index():
    return send_from_directory(STATIC_DIR, "index.html")


@app.post("/api/search")
def start_search():
    files = [f for f in request.files.getlist("photos") if f.filename]
    if not files:
        return jsonify(error="Add at least one outfit photo."), 400
    if len(files) > MAX_PHOTOS:
        return jsonify(error=f"Use {MAX_PHOTOS} photos or fewer."), 400
    for f in files:
        if pathlib.Path(f.filename).suffix.lower() not in ALLOWED_EXT:
            return jsonify(error=f"{f.filename} is not a supported image type."), 400

    req = ShoppingRequest(
        images=[(f.read(), f.filename) for f in files],
        country=request.form.get("country", "").strip(),
        currency=request.form.get("currency", "").strip(),
        budget=request.form.get("budget", "").strip(),
        sizes=request.form.get("sizes", "").strip(),
        notes=request.form.get("notes", "").strip(),
    )
    job_id = uuid.uuid4().hex
    with JOBS_LOCK:
        JOBS[job_id] = {"status": "running", "log": [], "results": None, "error": None}
    threading.Thread(target=_worker, args=(job_id, req), daemon=True).start()
    return jsonify(job_id=job_id)


@app.get("/api/jobs/<job_id>")
def job_status(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if job is None:
            return jsonify(error="Unknown job."), 404
        return jsonify(job)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
