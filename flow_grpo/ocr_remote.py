"""Lossless RGB transport; CPU OCR workers retain the repository's scorer."""
import io
import json
import os
import queue
import threading
import time
import urllib.request
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import numpy as np
from flow_grpo.pickscore_remote import encode_request

SERVICE = 'opfm-ocr-v1'
_scorer = None


def validate_prompts(prompts):
    if not isinstance(prompts, list) or not prompts:
        raise ValueError('Expected prompt list')
    for prompt in prompts:
        if not isinstance(prompt, str) or len(prompt.split('"')) < 3 or not prompt.split('"')[1].replace(' ', ''):
            raise ValueError('OCR prompt must contain nonempty double-quoted target text')


def remote_score(url):
    def score(images, prompts, metadata):
        del metadata
        validate_prompts(prompts)
        req = urllib.request.Request(url.rstrip('/') + '/score',
            data=encode_request(images, prompts),
            headers={'Content-Type': 'application/octet-stream'})
        with urllib.request.urlopen(req, timeout=180) as response:
            result = json.load(response)
        values = np.asarray(result.get('scores'), dtype=np.float32)
        if result.get('service') != SERVICE or values.shape != (len(prompts),) or not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
            raise ValueError('Invalid OCR service response')
        return values.tolist(), {}
    return score


def init_worker(model_dir, threads, ready):
    global _scorer
    try:
        from flow_grpo.ocr import OcrScorer
        _scorer = OcrScorer(model_dir=model_dir, cpu_threads=threads, strict=True)
        _scorer([np.full((512, 512, 3), 255, np.uint8)], ['a sign saying "HELLO"'])
        ready.put((os.getpid(), None))
    except Exception as exc:
        ready.put((os.getpid(), repr(exc)))
        raise


def run_job(images, prompts):
    start = time.perf_counter()
    values = _scorer(images, prompts)
    return values, time.perf_counter() - start, os.getpid()


class WorkerPool:
    max_batch = 32

    def __init__(self, model_dir, workers=8, threads=2):
        self.workers, self.threads = workers, threads
        self.lock = threading.Lock()
        self.slots = threading.BoundedSemaphore(64)
        self.pending = 0
        self.stats = dict(requests=0, images=0, inference_seconds=0., failures=0)
        ctx = mp.get_context('spawn')
        ready = ctx.Queue()
        self.pool = ProcessPoolExecutor(max_workers=workers, mp_context=ctx,
            initializer=init_worker, initargs=(model_dir, threads, ready))
        jobs = [self.pool.submit(run_job, [np.full((32, 32, 3), 255, np.uint8)],
                    ['a sign saying "HELLO"']) for _ in range(workers)]
        try:
            self.pids = []
            for _ in range(workers):
                pid, error = ready.get(timeout=120)
                if error:
                    raise RuntimeError(error)
                self.pids.append(pid)
            for job in jobs:
                job.result(timeout=30)
        except Exception:
            self.pool.shutdown(wait=False, cancel_futures=True)
            raise
        finally:
            ready.close()

    def score(self, images, prompts):
        if not self.slots.acquire(blocking=False):
            raise queue.Full('OCR queue full')
        with self.lock:
            self.pending += 1
        try:
            values, seconds, pid = self.pool.submit(run_job, images, prompts).result(timeout=170)
            arr = np.asarray(values)
            if arr.shape != (len(prompts),) or not np.isfinite(arr).all() or np.any((arr < 0) | (arr > 1)):
                raise ValueError('Invalid OCR output')
            with self.lock:
                self.stats['requests'] += 1
                self.stats['images'] += len(prompts)
                self.stats['inference_seconds'] += seconds
            return values
        except Exception:
            with self.lock:
                self.stats['failures'] += 1
            raise
        finally:
            with self.lock:
                self.pending -= 1
            self.slots.release()

    def snapshot(self):
        with self.lock:
            return {**self.stats, 'in_flight_requests': self.pending,
                'queued_requests': max(0, self.pending - self.workers),
                'workers': self.workers, 'cpu_threads_per_worker': self.threads,
                'worker_pids': self.pids, 'device': 'cpu', 'max_batch': self.max_batch}


def make_server(worker, host='127.0.0.1', port=18088):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            if len(args) > 1 and str(args[1]) != '200':
                super().log_message(fmt, *args)

        def reply(self, status, data):
            body = json.dumps(data).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path not in ('/health', '/stats'):
                return self.reply(404, {'error': 'Not found'})
            self.reply(200, {'service': SERVICE, 'ready': True, **worker.snapshot()})

        def do_POST(self):
            if self.path != '/score':
                return self.reply(404, {'error': 'Not found'})
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 64 * 1024 * 1024:
                    raise ValueError('Invalid request size')
                with np.load(io.BytesIO(self.rfile.read(length)), allow_pickle=False) as data:
                    images, prompts = data['images'], data['prompts'].tolist()
                validate_prompts(prompts)
                if images.dtype != np.uint8 or images.ndim != 4 or images.shape[-1] != 3 or len(images) != len(prompts) or not 1 <= len(prompts) <= worker.max_batch:
                    raise ValueError('Expected 1..32 uint8 NHWC RGB image/prompt pairs')
            except (ValueError, KeyError, OSError) as exc:
                return self.reply(400, {'error': str(exc)})
            try:
                values = worker.score(images, prompts)
                self.reply(200, {'service': SERVICE, 'scores': values})
            except queue.Full:
                self.reply(503, {'error': 'OCR queue full'})
            except Exception as exc:
                print('OCR request failed:', repr(exc), flush=True)
                self.reply(500, {'error': str(exc)})
    return ThreadingHTTPServer((host, port), Handler)


def main():
    import signal
    pool = WorkerPool(os.environ['OCR_MODEL_DIR'], int(os.getenv('OCR_WORKERS', '8')),
                      int(os.getenv('OCR_CPU_THREADS', '2')))
    server = make_server(pool, port=int(os.getenv('OCR_PORT', '18088')))
    def stop(signum, frame):
        threading.Thread(target=server.shutdown, daemon=True).start()
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    print(json.dumps({'service': SERVICE, 'ready': True, **pool.snapshot()}), flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()
        pool.pool.shutdown(wait=True, cancel_futures=True)


if __name__ == '__main__':
    main()
