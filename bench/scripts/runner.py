from concurrent.futures import ThreadPoolExecutor, as_completed, wait


def run_jobs(items, job, save, workers=4):
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(job, item) for item in items]
        saved = set()
        try:
            for future in as_completed(futures):
                save(future.result())
                saved.add(future)
        except BaseException:
            for future in futures:
                future.cancel()
            wait(futures)
            for future in futures:
                if future in saved or future.cancelled():
                    continue
                try:
                    result = future.result()
                except Exception:
                    continue
                save(result)
            raise
