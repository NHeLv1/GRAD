"""Lossless local HTTP transport and one-worker batching for PickScore."""
import io
import json
import os
import queue
import threading
import time
import urllib.request
from concurrent.futures import Future
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import numpy as np

SERVICE = 'opfm-pickscore-v1'


def encode_request(images, prompts):
    # Match the existing pickscore_score float-tensor -> uint8 conversion.
    if hasattr(images, 'detach'):
        images = (images.detach() * 255).round().clamp(0, 255).to(dtype=__import__('torch').uint8)
        images = images.cpu().numpy().transpose(0, 2, 3, 1)
    else:
        images = np.stack([np.asarray(image) for image in images])
    if images.dtype != np.uint8 or images.ndim != 4 or images.shape[-1] != 3:
        raise ValueError('Expected uint8 NHWC RGB images or float NCHW torch tensor')
    if len(images) != len(prompts) or not 1 <= len(images) <= 32:
        raise ValueError('Expected 1..32 image/prompt pairs per request')
    buf = io.BytesIO()
    np.savez(buf, images=images, prompts=np.asarray(prompts, dtype=np.str_))
    return buf.getvalue()


def remote_score(url):
    url = url.rstrip('/')
    def score(images, prompts, metadata):
        del metadata
        payload = encode_request(images, prompts)
        req = urllib.request.Request(url + '/score', data=payload,
                                     headers={'Content-Type': 'application/octet-stream'})
        # One connection per call: this closure is shared by training threads.
        with urllib.request.urlopen(req, timeout=180) as response:
            result = json.load(response)
        values = np.asarray(result['scores'], dtype=np.float32)
        if result.get('service') != SERVICE or values.shape != (len(prompts),) or not np.isfinite(values).all():
            raise ValueError('Invalid PickScore service response')
        return values.tolist(), {}
    return score


class BatchWorker:
    def __init__(self, scorer, max_batch=32, wait_ms=5):
        self.scorer, self.max_batch, self.wait_seconds = scorer, max_batch, wait_ms / 1000
        self.queue = queue.Queue(maxsize=256)
        self.closed = threading.Event()
        self.lock = threading.Lock()
        self.stats = {'requests': 0, 'images': 0, 'gpu_batches': 0, 'inference_seconds': 0.0, 'failures': 0}
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def submit(self, prompts, images):
        if not 1 <= len(prompts) <= self.max_batch or len(prompts) != len(images):
            raise ValueError('Invalid batch size')
        future = Future()
        self.queue.put_nowait((prompts, images, future))
        return future

    def snapshot(self):
        with self.lock:
            return {**self.stats, 'queued_requests': self.queue.qsize()}

    def _run(self):
        pending = None
        while not self.closed.is_set():
            try:
                job = pending if pending is not None else self.queue.get(timeout=0.1)
            except queue.Empty:
                continue
            pending = None
            jobs = [job]
            count = len(job[0])
            deadline = time.monotonic() + self.wait_seconds
            while count < self.max_batch:
                try:
                    nxt = self.queue.get(timeout=max(0, deadline-time.monotonic()))
                except queue.Empty:
                    break
                if count + len(nxt[0]) > self.max_batch:
                    pending = nxt
                    break
                jobs.append(nxt)
                count += len(nxt[0])
            try:
                prompts = [p for j in jobs for p in j[0]]
                images = [im for j in jobs for im in j[1]]
                t = time.perf_counter()
                scores = self.scorer(prompts, images)
                if hasattr(scores, 'detach'):
                    scores = scores.detach().float().cpu().numpy()
                scores = np.asarray(scores, dtype=np.float32)
                if scores.shape != (count,) or not np.isfinite(scores).all():
                    raise ValueError('Non-finite or malformed PickScore output')
                elapsed = time.perf_counter() - t
                offset = 0
                for pp, _, future in jobs:
                    future.set_result(scores[offset:offset+len(pp)].tolist())
                    offset += len(pp)
                with self.lock:
                    self.stats['requests'] += len(jobs)
                    self.stats['images'] += count
                    self.stats['gpu_batches'] += 1
                    self.stats['inference_seconds'] += elapsed
            except Exception as exc:
                with self.lock:
                    self.stats['failures'] += len(jobs)
                for _, _, future in jobs:
                    future.set_exception(exc)

    def close(self):
        self.closed.set()
        self.thread.join(timeout=5)


def make_server(worker, host='127.0.0.1', port=18087, info=None):
    info = dict(info or {})
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            if args and str(args[1] if len(args)>1 else '') not in ('200',):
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
            self.reply(200, {'service': SERVICE, 'ready': True, 'normalizer': 26,
                             'max_batch': worker.max_batch, **info, **worker.snapshot()})
        def do_POST(self):
            if self.path != '/score':
                return self.reply(404, {'error': 'Not found'})
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 64 * 1024 * 1024:
                    raise ValueError('Invalid request size')
                data = self.rfile.read(length)
                with np.load(io.BytesIO(data), allow_pickle=False) as archive:
                    pixels = archive['images']
                    prompts = archive['prompts'].tolist()
                if pixels.dtype != np.uint8 or pixels.ndim != 4 or pixels.shape[-1] != 3:
                    raise ValueError('Expected uint8 NHWC RGB images')
                if not isinstance(prompts, list) or not all(isinstance(p, str) for p in prompts):
                    raise ValueError('Expected prompt strings')
                from PIL import Image
                images = [Image.fromarray(im) for im in pixels]
                scores = worker.submit(prompts, images).result(timeout=170)
                self.reply(200, {'service': SERVICE, 'scores': scores})
            except (ValueError, KeyError) as exc:
                self.reply(400, {'error': str(exc)})
            except queue.Full:
                self.reply(503, {'error': 'Reward queue full'})
            except Exception as exc:
                print('PickScore request failed:', repr(exc), flush=True)
                self.reply(500, {'error': type(exc).__name__ + ': ' + str(exc)})
    return ThreadingHTTPServer((host, port), Handler)


def main():
    import torch
    from PIL import Image
    from flow_grpo.pickscore_scorer import PickScoreScorer
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    scorer = PickScoreScorer(device='cuda', dtype=torch.float32)
    scorer(['a red square'], [Image.new('RGB', (224, 224), 'red')])
    torch.cuda.synchronize()
    worker = BatchWorker(scorer, max_batch=32, wait_ms=5)
    server = make_server(worker, info={'dtype': 'float32', 'physical_gpu': os.environ.get('CUDA_VISIBLE_DEVICES'),
                                      'device': torch.cuda.get_device_name(0), 'workers': 1})
    print('PickScore ready on 127.0.0.1:18087; max_batch=32, worker=1', flush=True)
    try:
        server.serve_forever()
    finally:
        worker.close()
        server.server_close()


if __name__ == '__main__':
    main()
