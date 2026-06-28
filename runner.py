# runner.py
#
# STAGE 2 — actually running jobs over real time. Each running job
# gets its own async "task" that ticks forward one epoch at a time,
# sleeping seconds_per_epoch between each. When a job finishes all
# its epochs, it releases its GPUs, which lets the scheduler assign
# them to whoever's next in queue.
#
# This is the SAME asyncio pattern as Wager Trivia's countdown timer
# (asyncio.create_task + asyncio.sleep) — there, one timer ran in the
# background while the server kept handling other requests. Here,
# MULTIPLE jobs each run their own background task simultaneously,
# all sharing the same scheduler.

import asyncio
import random

from models import Job, JobStatus
from scheduler import Scheduler


# Probability a job randomly "crashes" on any given epoch — simulates
# real hardware/software failures in a training run. Set low enough
# that most jobs succeed, but failures genuinely happen sometimes.
CRASH_PROBABILITY = 0.03


class JobRunner:
    def __init__(self, scheduler: Scheduler):
        self.scheduler = scheduler
        # Tracks the asyncio task object for each currently-running job,
        # keyed by job_id — lets us CANCEL a specific job's task later,
        # which is exactly what preemption will need in stage 3.
        self.active_tasks: dict[int, asyncio.Task] = {}

    async def run_job(self, job: Job):
        """
        Runs ONE job forward, epoch by epoch, in real time. This
        function IS the asyncio task — it runs concurrently alongside
        every other running job's run_job() call, and alongside the
        scheduler's own periodic try_schedule() loop.
        """
        try:
            while not job.is_finished:
                await asyncio.sleep(job.seconds_per_epoch)

                # Simulate a random crash. random.random() gives a
                # float between 0 and 1; if it's below our threshold,
                # treat this as a failure.
                if random.random() < CRASH_PROBABILITY:
                    job.log(f"CRASHED after epoch {job.epochs_completed}.")
                    self.scheduler.release_job(job)

                    if job.retries_used < job.max_retries:
                        # Retry: go back into the queue, keeping
                        # epochs_completed as-is (checkpoint preserved,
                        # same as preemption) rather than starting over.
                        job.retries_used += 1
                        job.status = JobStatus.QUEUED
                        job.log(f"Requeued for retry ({job.retries_used}/{job.max_retries}).")
                        self.scheduler.queue.append(job)
                    else:
                        # Out of retries — this is now permanently FAILED.
                        job.status = JobStatus.FAILED
                        job.log("Exhausted all retries. Marked FAILED.")
                        self.scheduler.completed_jobs.append(job)

                    return

                job.epochs_completed += 1
                job.log(f"Completed epoch {job.epochs_completed}/{job.total_epochs}.")

            # Loop exited because is_finished became True.
            job.status = JobStatus.COMPLETED
            job.log("Job completed successfully.")
            self.scheduler.release_job(job)
            self.scheduler.completed_jobs.append(job)

        except asyncio.CancelledError:
            # This fires if something EXTERNALLY cancels this task —
            # which is exactly what preemption will do in stage 3.
            # We re-raise so asyncio knows the cancellation was handled,
            # rather than swallowing it silently.
            job.log(f"Task cancelled at epoch {job.epochs_completed} (preempted).")
            raise

    async def scheduling_loop(self, interval_seconds: float = 0.5):
        """
        Runs FOREVER, checking periodically whether any queued jobs
        can now be scheduled (e.g. because a GPU just freed up, or
        because a high-priority job needs to preempt a running one),
        and starting/cancelling run_job() tasks accordingly.
        """
        while True:
            preempted_jobs = self.scheduler.try_schedule()

            # For anything preempted THIS round, actually cancel its
            # real asyncio task — try_schedule() only updated the DATA
            # (the Job object's status, the scheduler's bookkeeping);
            # it doesn't touch asyncio at all. Cancelling the task is
            # what actually stops the job's run_job() coroutine from
            # continuing to execute.
            for job in preempted_jobs:
                task = self.active_tasks.get(job.job_id)
                if task and not task.done():
                    task.cancel()

            for job in self.scheduler.running:
                if job.job_id not in self.active_tasks or self.active_tasks[job.job_id].done():
                    task = asyncio.create_task(self.run_job(job))
                    self.active_tasks[job.job_id] = task

            await asyncio.sleep(interval_seconds)