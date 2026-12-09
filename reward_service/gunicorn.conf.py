import os

def _detect_num_devices() -> int:
    """Detect available CUDA devices in this environment.

    Falls back to 0 when torch/cuda is unavailable.
    """
    try:
        import torch  # type: ignore

        return int(torch.cuda.device_count())
    except Exception:
        return 0


# Set GENEVAL_GPU_IDS (for example, "7") to reserve only those cards for
# reward inference. Avoid initializing torch in the Gunicorn master in this case.
_gpu_ids = os.getenv("GENEVAL_GPU_IDS")
if _gpu_ids:
    GPU_IDS = [int(value) for value in _gpu_ids.split(",")]
else:
    _detected = _detect_num_devices()
    _count = int(os.getenv("NUM_DEVICES", str(_detected if _detected > 0 else 0)))
    GPU_IDS = list(range(_count))
NUM_DEVICES = len(GPU_IDS)
WORKERS_PER_GPU = int(os.getenv("GENEVAL_WORKERS_PER_GPU", "1"))
if WORKERS_PER_GPU < 1:
    raise ValueError("GENEVAL_WORKERS_PER_GPU must be positive")
# Reserve worker slots rather than exclusive GPUs, including during respawns.
WORKER_GPU_IDS = [gpu for gpu in GPU_IDS for _ in range(WORKERS_PER_GPU)]
USED_SLOTS = set()

# reward='deqa'
reward='geneval'
if reward=='deqa':
    port=18086
if reward=='geneval':
    port=18085

def pre_fork(server, worker):
    # The master reserves a slot without importing or initializing CUDA.
    if not WORKER_GPU_IDS:
        worker.gpu_slot = None
        return
    worker.gpu_slot = next(i for i in range(len(WORKER_GPU_IDS)) if i not in USED_SLOTS)
    USED_SLOTS.add(worker.gpu_slot)

def post_fork(server, worker):
    slot = getattr(worker, "gpu_slot", None)
    gpu = WORKER_GPU_IDS[slot] if slot is not None else None
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu) if gpu is not None else ""
    server.log.info("GenEval worker pid=%s physical_gpu=%s slot=%s", worker.pid, gpu, slot)

def child_exit(server, worker):
    slot = getattr(worker, "gpu_slot", None)
    if slot is not None:
        USED_SLOTS.discard(slot)

# Gunicorn Configuration
bind = f"127.0.0.1:{port}"
# for cross node access
# bind = "0.0.0.0:18085"
workers = len(WORKER_GPU_IDS) if WORKER_GPU_IDS else 1
preload_app = False
threads = 1
worker_class = "sync"
timeout = 300
