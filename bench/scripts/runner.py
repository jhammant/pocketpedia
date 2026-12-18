from concurrent.futures import ThreadPoolExecutor, as_completed, wait
import json


def completed_ids(path):
    try:
        with open(path) as source:
            return {json.loads(line)["id"] for line in source}
    except FileNotFoundError:
        return set()


def run_jobs(items, job, save, workers=4, *, progress=(), interval=25):
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(job, item) for item in items]
        attempted = set()
        try:
            for n, future in enumerate(as_completed(futures)):
                result = future.result()
                # A failed write may already have reached disk. Never replay it.
                attempted.add(future)
                save(result)
                if progress and n % interval == 0:
                    print(*progress, n, "/", len(futures), flush=True)
        except BaseException as error:
            for future in futures:
                future.cancel()
            wait(futures)
            for future in futures:
                if future in attempted or future.cancelled() or future.exception() is not None:
                    continue
                try:
                    save(future.result())
                except Exception as exc:
                    error.add_note(f"Could not save another completed result: {exc}")
            raise
