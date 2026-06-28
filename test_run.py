# test_run.py
#
# A quick manual test: submit jobs, run the scheduling loop for a
# fixed amount of real time, then print the final state. Run with:
#   python3 test_run.py

import asyncio
from scheduler import Scheduler
from runner import JobRunner


async def main():
    scheduler = Scheduler(num_gpus=4)
    runner = JobRunner(scheduler)

    # Short seconds_per_epoch so this test finishes quickly — a few
    # seconds of real time, not minutes.
    scheduler.submit_job("low-priority-job", priority=1, total_epochs=5, gpus_required=2, seconds_per_epoch=1)
    scheduler.submit_job("high-priority-job", priority=10, total_epochs=3, gpus_required=2, seconds_per_epoch=1)
    scheduler.submit_job("medium-job", priority=5, total_epochs=4, gpus_required=2, seconds_per_epoch=1)

    # Start the scheduling loop as a background task, run everything
    # for 8 real seconds, then stop and print results.
    loop_task = asyncio.create_task(runner.scheduling_loop(interval_seconds=0.5))

    for second in range(8):
        await asyncio.sleep(1)
        running_names = [j.name for j in scheduler.running]
        queued_names = [j.name for j in scheduler.queue]
        print(f"[t={second+1}s] Running: {running_names} | Queued: {queued_names} | Free GPUs: {scheduler.free_gpu_count()}")

    loop_task.cancel()


if __name__ == "__main__":
    asyncio.run(main())