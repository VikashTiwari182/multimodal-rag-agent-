import time
from concurrent.futures import ThreadPoolExecutor


def dummy_task(chunk_id):
    time.sleep(2)
    return chunk_id


start = time.time()

with ThreadPoolExecutor(max_workers=3) as executor:
    results = list(
        executor.map(dummy_task, range(1, 7))
    )

print("Results:", results)
print("Total time:", round(time.time() - start, 2))