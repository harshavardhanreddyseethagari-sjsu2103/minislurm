# MiniSlurm — A Simulated ML Job Scheduler

A from-scratch simulation of an HPC-style job scheduler, built to
understand the resource allocation, preemption, and failure-recovery
concepts behind real schedulers like Slurm and PBS — the same class of
system used to run GPU clusters for ML training.

**Live demo:** _add your deployment URL here once deployed_

## Why this project exists

Most "ML projects" demonstrate training a model. This one deliberately
does the opposite — it has nothing to do with model accuracy, and
everything to do with the infrastructure that decides WHO gets to train,
WHEN, and what happens when something fails mid-run. That's the layer
real ML infrastructure teams own.

I'd previously used PBS on NCAR's Derecho cluster for my own research
workloads (submitting jobs, requesting resources, dealing with wall-time
limits and queue contention) without ever building the scheduling logic
itself. This project closes that gap — implementing the actual decision-
making a scheduler performs, not just using one.

## What this project covers

| Concept | What's implemented |
|---|---|
| Resource allocation | A fixed pool of simulated GPU resources; jobs request a specific count and are matched to available resources |
| Priority scheduling | Jobs are queued and assigned in priority order, not strictly first-come-first-served |
| Preemption | A higher-priority job arriving with no free resources can interrupt a running lower-priority job, reclaiming its resources immediately |
| Checkpoint-based recovery | A preempted or crashed job resumes from its last completed epoch — progress isn't lost, mirroring real checkpoint/resume behavior in ML training frameworks |
| Failure simulation & retry policy | Jobs can randomly "crash" mid-run; a bounded retry count determines whether they're automatically requeued or permanently marked failed |
| Permanent job history | Every job's full lifecycle (including crashes, preemptions, retries) is tracked and never silently dropped, even after reaching a terminal state |
| Live dashboard | Real-time WebSocket-driven visualization of GPU occupancy, the running/queued/completed job lists, and live progress bars |

## Architecture notes / honest limitations

- **This is a simulation on a single machine**, not a real multi-node
  cluster — "GPUs" are an in-memory abstraction (a countable resource
  pool), not actual hardware. The scheduling ALGORITHM and failure
  semantics are real; the execution environment is not.
- **Scheduling policy is simple priority order**, with no fair-share
  weighting (a real HPC center would also track per-user historical
  usage to prevent one user monopolizing the cluster — a known,
  named concept I didn't implement here, by scope choice).
- **No real distributed coordination** — everything runs in a single
  Python process using asyncio concurrency, not actual networked
  nodes communicating over a real network.

## Running locally

```bash
pip install -r requirements.txt
uvicorn server:app --reload
# visit http://localhost:8000/
```

## Running with Docker

```bash
docker build -t minislurm .
docker run -p 8000:8000 minislurm
```

## Project structure

- `models.py` — Job, JobStatus, GPUResource data structures
- `scheduler.py` — the core scheduling algorithm, including preemption logic
- `runner.py` — async execution loop: runs jobs epoch-by-epoch in real time, handles crashes and retries
- `server.py` — FastAPI wrapper exposing job submission and a live WebSocket state feed
- `static/index.html` — the dashboard