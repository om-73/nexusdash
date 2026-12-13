from fastapi import APIRouter, HTTPException, BackgroundTasks, Request
from fastapi.responses import StreamingResponse
import asyncio
import uuid
import time
import json
from typing import Dict, Any, Optional

router = APIRouter()

# In-memory Job Registry (100% free, thread-safe for local execution)
jobs_store: Dict[str, Dict[str, Any]] = {}

def update_job(job_id: str, status: str = None, progress: int = None, log_msg: str = None, result: Any = None, error: str = None):
    if job_id in jobs_store:
        job = jobs_store[job_id]
        if status: job["status"] = status
        if progress is not None: job["progress"] = progress
        if log_msg: job["logs"].append(f"[{time.strftime('%H:%M:%S')}] {log_msg}")
        if result is not None: job["result"] = result
        if error is not None: job["error"] = error
        job["updated_at"] = time.time()

def _execute_background_job(job_id: str, job_type: str, payload: dict, session_id: str):
    from ...core import state
    # Bind session context
    token = state.current_session_id.set(session_id)
    try:
        update_job(job_id, status="running", progress=10, log_msg=f"Dispatched background execution for {job_type}...")

        if job_type == "agent_run":
            from ...services.agent_service import run_autonomous_agent
            goal = payload.get("goal") or payload.get("query")
            dataset_name = payload.get("dataset_name")
            update_job(job_id, progress=30, log_msg=f"Running Autonomous Agent pipeline with goal: '{goal}'")
            res = run_autonomous_agent(goal=goal, dataset_name=dataset_name)
            update_job(job_id, status="completed", progress=100, log_msg="Autonomous Agent pipeline completed.", result=res)

        elif job_type == "train":
            from .ml import train_model
            from ...schemas.actions import TrainRequest
            req = TrainRequest(**payload)
            update_job(job_id, progress=40, log_msg="Executing model training in background...")
            res = train_model(req)
            update_job(job_id, status="completed", progress=100, log_msg="Model training finalized.", result=res)

        else:
            time.sleep(1)
            update_job(job_id, status="completed", progress=100, log_msg=f"Job {job_type} finished.", result={"message": "Completed"})

    except Exception as e:
        import traceback
        err_str = str(e) or traceback.format_exc()
        print(f"[Async Job Error] Job {job_id} failed: {err_str}")
        update_job(job_id, status="failed", progress=100, error=err_str, log_msg=f"Error: {err_str}")
    finally:
        state.current_session_id.reset(token)

@router.post("/jobs/submit")
def submit_job(body: Dict[str, Any], background_tasks: BackgroundTasks, request: Request):
    job_type = body.get("type", "generic")
    payload = body.get("payload", {})
    session_id = body.get("session_id") or request.headers.get("X-Session-ID") or "default"

    job_id = str(uuid.uuid4())
    jobs_store[job_id] = {
        "job_id": job_id,
        "type": job_type,
        "session_id": session_id,
        "status": "queued",
        "progress": 0,
        "logs": [f"[{time.strftime('%H:%M:%S')}] Job submitted to queue."],
        "result": None,
        "error": None,
        "created_at": time.time(),
        "updated_at": time.time()
    }

    background_tasks.add_task(_execute_background_job, job_id, job_type, payload, session_id)

    return {
        "job_id": job_id,
        "status": "queued",
        "message": f"Job {job_id} successfully queued for background execution."
    }

@router.get("/jobs/{job_id}/status")
def get_job_status(job_id: str):
    if job_id not in jobs_store:
        raise HTTPException(status_code=404, detail="Job not found")
    return jobs_store[job_id]

@router.get("/jobs/{job_id}/stream")
async def stream_job_progress(job_id: str):
    if job_id not in jobs_store:
        raise HTTPException(status_code=404, detail="Job not found")

    async def event_generator():
        last_log_len = 0
        while True:
            if job_id not in jobs_store:
                break
            job = jobs_store[job_id]
            new_logs = job["logs"][last_log_len:]
            last_log_len = len(job["logs"])

            payload = {
                "job_id": job["job_id"],
                "status": job["status"],
                "progress": job["progress"],
                "new_logs": new_logs,
                "completed": job["status"] in ["completed", "failed"],
                "error": job["error"]
            }
            if job["status"] == "completed":
                payload["result"] = job["result"]

            yield f"data: {json.dumps(payload)}\n\n"

            if job["status"] in ["completed", "failed"]:
                break
            await asyncio.sleep(0.5)

    return StreamingResponse(event_generator(), media_type="text/event-stream")
