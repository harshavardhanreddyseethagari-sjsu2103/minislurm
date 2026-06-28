# models.py
#
# STAGE 1 — the core data structures. No scheduling logic yet, no
# simulation loop — just defining WHAT a Job and a GPU resource ARE,
# the same way Task/Priority in your Swift project came before any
# menu system or business logic.

from enum import Enum
from dataclasses import dataclass, field


# ── Job status ──────────────────────────────────────────────────
# An Enum, same concept as Swift's Priority enum — a fixed, named set
# of valid states. A job can ONLY ever be in one of these states,
# never some arbitrary string that could have a typo.
class JobStatus(Enum):
    QUEUED = "queued"         # waiting for a free resource
    RUNNING = "running"       # currently executing
    PREEMPTED = "preempted"   # was running, got bumped by a higher-priority job
    COMPLETED = "completed"   # finished all epochs successfully
    FAILED = "failed"         # crashed and ran out of retry attempts


# ── Job ─────────────────────────────────────────────────────────
# @dataclass is Python's lightweight way to define a class that's
# mostly just a bundle of fields — similar in SPIRIT to a Swift struct:
# it auto-generates __init__, so you don't hand-write the constructor.
@dataclass
class Job:
    job_id: int
    name: str
    priority: int                  # higher number = higher priority
    total_epochs: int
    gpus_required: int
    seconds_per_epoch: float = 1.0  # how long ONE epoch takes, simulated

    # Fields with a default value must come after fields without one —
    # same rule Python enforces here as positional-vs-keyword arguments
    # generally.
    epochs_completed: int = 0
    status: JobStatus = JobStatus.QUEUED

    # How many times this job is allowed to automatically retry after
    # a crash, before being permanently marked FAILED. Mirrors a real
    # concept: most HPC schedulers and ML training frameworks support
    # a retry/requeue policy for exactly this reason — transient
    # hardware or network failures shouldn't permanently kill a job
    # that was otherwise fine.
    max_retries: int = 2
    retries_used: int = 0

    # assigned_gpus tracks WHICH specific GPU resource ids this job is
    # currently occupying, once it's running — empty while queued.
    assigned_gpus: list[int] = field(default_factory=list)

    # A simple history log, useful later for the dashboard and for
    # debugging — every state change gets appended here as a string.
    history: list[str] = field(default_factory=list)

    @property
    def is_finished(self) -> bool:
        """A convenience check — True once the job has run all its epochs."""
        return self.epochs_completed >= self.total_epochs

    def log(self, message: str):
        self.history.append(message)


# ── GPU resource ────────────────────────────────────────────────
# Deliberately minimal: a GPU either has a job on it, or it doesn't.
@dataclass
class GPUResource:
    gpu_id: int
    job_id: int | None = None   # None means free; otherwise, which job owns it

    @property
    def is_free(self) -> bool:
        return self.job_id is None