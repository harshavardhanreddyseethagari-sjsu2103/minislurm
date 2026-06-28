# scheduler.py
#
# STAGE 1 continued — the decision-making logic. This is the actual
# "Slurm-like" part: given a queue of jobs and a fixed pool of GPUs,
# decide who runs, in what order, and what happens when priorities
# collide.
#
# NEW TERM: "scheduling algorithm" — this just means "the rule the
# scheduler follows to decide what runs next." Ours is intentionally
# simple right now: highest priority number wins. Real Slurm supports
# much more complex algorithms (fair-share, backfill, etc.) — we're
# building the simplest correct version first, same as starting with
# Phase 1 CLI before Phase 2 SwiftUI.

from models import Job, JobStatus, GPUResource


class Scheduler:
    def __init__(self, num_gpus: int):
        # The full pool of GPU resources this "cluster" has. Fixed at
        # startup — same as a real cluster having a fixed hardware count.
        self.gpus: list[GPUResource] = [GPUResource(gpu_id=i) for i in range(num_gpus)]

        # Jobs waiting for resources, NOT yet assigned to any GPU.
        self.queue: list[Job] = []

        # Jobs currently occupying GPUs, actively "running."
        self.running: list[Job] = []

        # Jobs that have reached a TERMINAL state (completed or failed)
        # — kept permanently for visibility, never silently discarded.
        # Without this, a crashed job would simply vanish from every
        # tracked list, with no record anywhere that it ever existed.
        self.completed_jobs: list[Job] = []

        self._next_job_id = 1

    def submit_job(self, name: str, priority: int, total_epochs: int,
                    gpus_required: int, seconds_per_epoch: float = 1.0) -> Job:
        """
        Creates a new Job and adds it to the queue. This is the
        equivalent of `sbatch` in real Slurm — the act of SUBMITTING
        work to the scheduler, which does NOT mean it starts running
        immediately; it just means it's now eligible to be considered.
        """
        job = Job(
            job_id=self._next_job_id,
            name=name,
            priority=priority,
            total_epochs=total_epochs,
            gpus_required=gpus_required,
            seconds_per_epoch=seconds_per_epoch,
        )
        self._next_job_id += 1
        self.queue.append(job)
        job.log(f"Submitted with priority {priority}, needs {gpus_required} GPU(s).")
        return job

    def free_gpu_count(self) -> int:
        return sum(1 for g in self.gpus if g.is_free)

    def _assign_gpus_to_job(self, job: Job):
        """
        Finds enough FREE GPUs for this job and marks them occupied.
        Assumes the caller already confirmed enough are free — this
        function just does the actual bookkeeping.
        """
        free_gpus = [g for g in self.gpus if g.is_free][:job.gpus_required]
        for gpu in free_gpus:
            gpu.job_id = job.job_id
            job.assigned_gpus.append(gpu.gpu_id)

        job.status = JobStatus.RUNNING
        self.running.append(job)
        job.log(f"Started on GPUs {job.assigned_gpus}.")

    def _find_preemption_candidate(self, job: Job) -> list[Job]:
        """
        Looks for currently-RUNNING job(s) with LOWER priority than the
        given job, whose combined freed GPUs would be enough to let
        `job` run. Returns the list of jobs to preempt, or an empty
        list if no valid preemption would free up enough resources.

        NEW TERM: this whole function IS "preemption logic" — the rule
        for deciding WHO gets bumped, not just THAT preemption can
        happen. Real schedulers have much more nuanced versions of
        this (e.g. preferring to bump the job closest to its own start,
        to minimize wasted partial progress) — ours uses the simplest
        fair rule: only ever bump something with strictly lower priority,
        and bump as FEW jobs as possible to free enough room.
        """
        # Only consider running jobs that are LOWER priority than the
        # incoming job — we never preempt something equal or higher.
        candidates = sorted(
            [j for j in self.running if j.priority < job.priority],
            key=lambda j: j.priority   # lowest priority first — bump the least valuable job(s) first
        )

        freed_gpus = 0
        to_preempt = []
        for candidate in candidates:
            to_preempt.append(candidate)
            freed_gpus += len(candidate.assigned_gpus)
            if freed_gpus >= job.gpus_required:
                return to_preempt

        # Even bumping every eligible candidate wouldn't free enough
        # GPUs — preemption wouldn't actually help, so don't do it.
        return []

    def try_schedule(self) -> list[Job]:
        """
        THE CORE SCHEDULING STEP, now preemption-aware. Returns the
        list of jobs that got PREEMPTED this round (empty if none),
        so the caller (the runner) knows which running tasks it needs
        to actually cancel.
        """
        self.queue.sort(key=lambda j: j.priority, reverse=True)

        preempted_this_round = []
        still_queued = []

        for job in self.queue:
            if self.free_gpu_count() >= job.gpus_required:
                self._assign_gpus_to_job(job)
                continue

            # Not enough free GPUs right now — can we PREEMPT something
            # lower priority to make room, rather than just waiting?
            candidates = self._find_preemption_candidate(job)
            if candidates:
                for victim in candidates:
                    self.release_job(victim)
                    victim.status = JobStatus.PREEMPTED
                    victim.log(f"Preempted by job '{job.name}' (priority {job.priority}).")
                    preempted_this_round.append(victim)
                    # The victim goes back into the queue, NOT lost —
                    # it'll be picked up again once resources free up.
                    self.queue.append(victim)

                self._assign_gpus_to_job(job)
            else:
                still_queued.append(job)

        self.queue = still_queued
        return preempted_this_round

    def release_job(self, job: Job):
        """
        Frees up the GPUs a job was using — called when a job finishes,
        fails, or gets preempted. The GPUs become available for the
        NEXT call to try_schedule() to hand out again.
        """
        for gpu in self.gpus:
            if gpu.job_id == job.job_id:
                gpu.job_id = None
        job.assigned_gpus = []
        if job in self.running:
            self.running.remove(job)