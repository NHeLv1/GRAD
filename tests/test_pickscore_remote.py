import concurrent.futures
import threading
import unittest
import urllib.request
import urllib.error
import numpy as np
from flow_grpo.pickscore_remote import BatchWorker, make_server, remote_score


class RemoteTests(unittest.TestCase):
    def setUp(self):
        self.calls=[]
        def score(prompts, images):
            self.calls.append(len(prompts))
            return [int(p) + int(np.asarray(im)[0,0,0])/256 for p,im in zip(prompts,images)]
        self.worker=BatchWorker(score, max_batch=32, wait_ms=25)
        try:
            self.server=make_server(self.worker,port=0)
        except PermissionError:
            self.worker.close()
            self.skipTest('Local loopback sockets are disabled in this environment')
        self.thread=threading.Thread(target=self.server.serve_forever,daemon=True);self.thread.start()
        self.url='http://127.0.0.1:'+str(self.server.server_port)
        self.client=remote_score(self.url)
    def tearDown(self):
        self.server.shutdown();self.server.server_close();self.worker.close();self.thread.join()
    def test_concurrent_requests_keep_alignment_and_lossless_pixels(self):
        barrier=threading.Barrier(7)
        def run(rank):
            pixels=np.full((4,8,8,3),rank*17,dtype=np.uint8)
            prompts=[str(rank*4+i) for i in range(4)]
            barrier.wait()
            got,_=self.client(pixels,prompts,[{}]*4)
            np.testing.assert_allclose(got,[rank*4+i+rank*17/256 for i in range(4)],rtol=0,atol=1e-6)
        with concurrent.futures.ThreadPoolExecutor(max_workers=7) as pool:list(pool.map(run,range(7)))
        self.assertEqual(sum(self.calls),28)
        self.assertLessEqual(max(self.calls),32)
    def test_batch_capacity_and_failure_recovery(self):
        fs=[self.worker.submit([str(i)]*n,[np.zeros((2,2,3),np.uint8)]*n) for i,n in enumerate([28,16,4,32])]
        self.assertEqual([len(f.result(5)) for f in fs],[28,16,4,32])
        self.assertLessEqual(max(self.calls),32)
        with self.assertRaises(ValueError):self.worker.submit(['bad'],[np.zeros((2,2,3),np.uint8)]).result(5)
        self.assertEqual(self.worker.submit(['3'],[np.zeros((2,2,3),np.uint8)]).result(5),[3.0])
    def test_bad_requests_rejected(self):
        with self.assertRaises(ValueError):self.client(np.zeros((2,2,2,3),np.uint8),['1'],[{}])
        with self.assertRaises(urllib.error.HTTPError) as caught:
            urllib.request.urlopen(urllib.request.Request(self.url+'/score',data=b'not npz'))
        self.assertEqual(caught.exception.code,400)

class WorkerTests(unittest.TestCase):
    def test_batching_alignment_capacity_recovery_without_socket(self):
        calls=[]
        def score(prompts, images):
            calls.append(len(prompts))
            return [int(p) + int(np.asarray(im)[0,0,0])/256 for p,im in zip(prompts,images)]
        worker=BatchWorker(score, max_batch=32, wait_ms=25)
        try:
            requests=[worker.submit([str(rank*4+i) for i in range(4)],
                [np.full((8,8,3),rank*17,np.uint8)]*4) for rank in range(7)]
            for rank,f in enumerate(requests):
                np.testing.assert_allclose(f.result(5), [rank*4+i+rank*17/256 for i in range(4)])
            self.assertEqual(sum(calls),28)
            self.assertLessEqual(max(calls),32)
            with self.assertRaises(ValueError):worker.submit(['bad'],[np.zeros((2,2,3),np.uint8)]).result(5)
            self.assertEqual(worker.submit(['3'],[np.zeros((2,2,3),np.uint8)]).result(5),[3.0])
        finally:
            worker.close()

if __name__=='__main__':unittest.main(verbosity=2)
