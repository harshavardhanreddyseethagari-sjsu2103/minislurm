# server.py
#
# Wraps the scheduler + runner in a FastAPI app. Broadcasts the FULL
# system state (GPUs, running jobs, queue, completed jobs) over a
# WebSocket every tick, so the dashboard always shows a fresh,
# accurate snapshot — same "server is the source of truth" principle
# from every previous project's live features.

import asyncio
import json
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from pydantic import BaseModel

from scheduler import Scheduler
from runner import JobRunner

app = FastAPI()

NUM_GPUS = 6
scheduler = Scheduler(num_gpus=NUM_GPUS)
runner = JobRunner(scheduler)

connected_clients: list[WebSocket] = []


def serialize_state() -> dict:
    """
    Converts the current scheduler state into a plain dict/JSON-safe
    structure — the same "translate internal objects into a wire
    format" idea as every WebSocket message in past projects.
    """
    def job_to_dict(job):
        return {
            "job_id": job.job_id,
            "name": job.name,
            "priority": job.priority,
            "status": job.status.value,
            "epochs_completed": job.epochs_completed,
            "total_epochs": job.total_epochs,
            "gpus_required": job.gpus_required,
            "assigned_gpus": job.assigned_gpus,
            "retries_used": job.retries_used,
            "max_retries": job.max_retries,
            "history": job.history[-5:],   # only the last 5 lines, to keep messages small
        }

    return {
        "type": "state_update",
        "gpus": [{"gpu_id": g.gpu_id, "job_id": g.job_id} for g in scheduler.gpus],
        "running": [job_to_dict(j) for j in scheduler.running],
        "queue": [job_to_dict(j) for j in scheduler.queue],
        "completed": [job_to_dict(j) for j in scheduler.completed_jobs[-10:]],  # last 10 only
    }


async def broadcast_state():
    """
    Runs forever, pushing the current state to every connected client
    on a fixed interval — this is what makes the dashboard feel "live"
    without the browser ever having to ask for an update itself.
    """
    payload_interval = 0.5
    while True:
        if connected_clients:
            payload = json.dumps(serialize_state())
            for client in connected_clients[:]:
                try:
                    await client.send_text(payload)
                except Exception:
                    if client in connected_clients:
                        connected_clients.remove(client)
        await asyncio.sleep(payload_interval)


@app.on_event("startup")
async def on_startup():
    # Start BOTH background loops when the server boots: the scheduler's
    # own decision loop, and our new state-broadcasting loop.
    asyncio.create_task(runner.scheduling_loop(interval_seconds=0.5))
    asyncio.create_task(broadcast_state())


@app.get("/")
async def homepage():
    return FileResponse("static/index.html")


class SubmitJobRequest(BaseModel):
    name: str
    priority: int
    total_epochs: int
    gpus_required: int
    seconds_per_epoch: float = 1.0


@app.post("/submit-job")
async def submit_job(req: SubmitJobRequest):
    job = scheduler.submit_job(
        name=req.name,
        priority=req.priority,
        total_epochs=req.total_epochs,
        gpus_required=req.gpus_required,
        seconds_per_epoch=req.seconds_per_epoch,
    )
    return {"job_id": job.job_id, "status": "submitted"}


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    connected_clients.append(websocket)
    try:
        while True:
            # We don't actually need to RECEIVE anything from the
            # client on this socket — it's purely a one-way broadcast
            # channel. We still need to await something, though, or
            # this loop would spin pointlessly; receive_text() just
            # waits here until the client disconnects.
            await websocket.receive_text()
    except WebSocketDisconnect:
        connected_clients.remove(websocket)