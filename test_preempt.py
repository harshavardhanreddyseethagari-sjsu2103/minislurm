# test_preempt.py
#
# Deliberately tests preemption: fill the cluster with low-priority
# long-running jobs, then submit a high-priority job partway through
# and confirm it bumps one of them.

import asyncio
from scheduler import Scheduler
from runner import JobRunner


async def main():
    scheduler = Scheduler(num_gpus=4)
    runner = JobRunner(scheduler)

    # Two low-priority jobs that together use ALL 4 GPUs, with enough
    # epochs to still be running when we submit the urgent job.
    scheduler.submit_job("background-job-1", priority=1, total_epochs=10, gpus_required=2, seconds_per_epoch=1)
    scheduler.submit_job("background-job-2", priority=1, total_epochs=10, gpus_required=2, seconds_per_epoch=1)

    loop_task = asyncio.create_task(runner.scheduling_loop(interval_seconds=0.5))

    # Let them get going for 2 seconds first.
    await asyncio.sleep(2)
    print(f"[before urgent submit] Running: {[j.name for j in scheduler.running]}")
    for j in scheduler.running:
        print(f"  {j.name}: {j.epochs_completed} epochs completed so far")

    # NOW submit an urgent job needing 2 GPUs — none are free, so this
    # should trigger preemption of ONE of the background jobs.
    urgent = scheduler.submit_job("urgent-job", priority=10, total_epochs=3, gpus_required=2, seconds_per_epoch=1)

    for second in range(6):
        await asyncio.sleep(1)
        running_names = [j.name for j in scheduler.running]
        queued_names = [j.name for j in scheduler.queue]
        print(f"[t={second+1}s after urgent submit] Running: {running_names} | Queued: {queued_names}")

    loop_task.cancel()

    # Print the FULL history of the job that got preempted, to confirm
    # it remembered its progress rather than losing it.
    preempted_job = [j for j in [urgent] + scheduler.running + scheduler.queue if j.name in ("background-job-1", "background-job-2")]
    print("\n--- Job histories ---")
    for j in scheduler.running + scheduler.queue:
        print(f"\n{j.name} (epochs_completed={j.epochs_completed}):")
        for line in j.history:
            print(f"  {line}")


if __name__ == "__main__":
    asyncio.run(main())