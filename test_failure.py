# test_failure.py
#
# Forces a higher crash probability temporarily, to actually OBSERVE a
# failure happen within a short test run, rather than waiting for the
# default low-probability random chance to eventually trigger one.

import asyncio
import runner as runner_module
from scheduler import Scheduler
from runner import JobRunner

# Temporarily crank up the crash chance so we reliably see one during
# this short test — monkeypatching the module-level constant directly.
runner_module.CRASH_PROBABILITY = 0.4


async def main():
    scheduler = Scheduler(num_gpus=2)
    runner = JobRunner(scheduler)

    scheduler.submit_job("flaky-job", priority=5, total_epochs=15, gpus_required=2, seconds_per_epoch=0.3)

    loop_task = asyncio.create_task(runner.scheduling_loop(interval_seconds=0.2))

    for second in range(8):
        await asyncio.sleep(1)
        running_names = [j.name for j in scheduler.running]
        queued_names = [j.name for j in scheduler.queue]
        print(f"[t={second+1}s] Running: {running_names} | Queued: {queued_names}")

    loop_task.cancel()

    all_jobs = scheduler.running + scheduler.queue + scheduler.completed_jobs
    print("\n--- Job history ---")
    for j in all_jobs:
        print(f"\n{j.name} (status={j.status.value}, epochs_completed={j.epochs_completed}, retries_used={j.retries_used}):")
        for line in j.history:
            print(f"  {line}")


if __name__ == "__main__":
    asyncio.run(main())