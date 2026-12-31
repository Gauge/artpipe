"""Use one priority-1 broker lease for each model's full benchmark batch."""

from contextlib import contextmanager
import os
import time


@contextmanager
def gpu_batch(model, vram_mib):
    import broker_runner

    request = {"model": model, "transient": True, "task": f"lightkeys:{model}",
               "resources": {"vram_mib": vram_mib, "source": "lightkeys_bench", "hard_limit": True}}
    print(f"Waiting for {model} lease", flush=True)
    key = "ARTPIPE_BROKER_HELD"
    previous = os.environ.get(key)
    with broker_runner.gpu(request, 1, lambda: None):
        print(f"Acquired {model} lease", flush=True)
        start = time.monotonic()
        os.environ[key] = "1"
        try:
            yield
        finally:
            if previous is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = previous
            print(f"{model} lease used {time.monotonic() - start:.1f}s", flush=True)
