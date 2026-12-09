"""CPU checks for reverse KL, production coefficient replay, and 7-rank DDP.

Runs the existing forward-KL/JS/alpha suite too. No diffusion model, reward
service, model checkpoint, CUDA device, or SwanLab run is created.
"""
from pathlib import Path
import os
import sys
import tempfile
import unittest

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
try:
    from accelerate import Accelerator
except ImportError:
    Accelerator = None

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_cross_rank_fdiv as original

ROOT = original.ROOT
sys.path.insert(0, str(ROOT))
from config.reproduce import get_config


def ddp_reverse_worker(rank, world, init_file, result_dir):
    torch.set_num_threads(1)
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(world), LOCAL_RANK=str(rank),
                      LOCAL_WORLD_SIZE=str(world), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    dist.init_process_group("gloo", init_method="file://" + init_file, rank=rank, world_size=world)
    for source in ("train_logprob", "trajectory_fm"):
        cfg = original.config(world=world, batch=4, k=28, epochs=2, source=source, kind="reverse_kl")
        cfg.train.advantage_max = 1.0
        samples = original.samples_for(rank, world, cfg)
        acc = Accelerator(cpu=True, gradient_accumulation_steps=cfg.train.gradient_accumulation_steps)
        terms, coeff = original.prepare_cross_rank_terms(acc, samples, cfg, original.compute)
        records = [original.samples_for(r, world, cfg) for r in range(world)]
        count = world * 4 * 2
        features = torch.sin(torch.arange(3 * count * 3, dtype=torch.float64).reshape(3, count, 3) * .13)
        expected, p, q = original.reference_gradient(records, cfg, features)
        torch.testing.assert_close(terms['target_distribution'], p, rtol=1e-10, atol=1e-10)
        torch.testing.assert_close(terms['model_distribution'], q, rtol=1e-10, atol=1e-10)
        model = acc.prepare(torch.nn.Linear(3, 1, bias=False).double())
        with torch.no_grad():
            model.module.weight.zero_()
        keys = samples['fdiv_group_ids'] * 28 + samples['fdiv_candidate_ids']
        perm = torch.randperm(len(keys), generator=torch.Generator().manual_seed(900 + rank))
        b = cfg.train.batch_size
        for i in range(cfg.train.gradient_accumulation_steps):
            chosen = perm[i*b:(i+1)*b]
            x = features[:, keys[chosen]]
            with acc.accumulate(model):
                micro = b if source == 'train_logprob' else 1
                for start in range(0, b, micro):
                    end = min(start+micro, b)
                    out = model(x[:, start:end]).squeeze(-1)
                    reg = (.003*(out-.1).square().sum() + (out+.05).square().sum()) / (3*b)
                    acc.backward((out * coeff[chosen[start:end]][None, :]).sum() + reg)
        assert acc.sync_gradients
        w = torch.zeros(3, dtype=torch.float64, requires_grad=True)
        out = features @ w
        reg = .003*(out-.1).square().mean() + (out+.05).square().mean()
        expected = expected + torch.autograd.grad(reg, w)[0]
        actual = model.module.weight.grad[0]
        torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-10)
        Path(result_dir, f'{rank}_{source}.txt').write_text(str((actual-expected).abs().max().item()))
    dist.destroy_process_group()


class ReverseKLTests(unittest.TestCase):
    def test_value_and_nonuniform_gradient(self):
        torch.manual_seed(27)
        p = torch.softmax(torch.randn(3, 28, dtype=torch.float64), -1)
        s = torch.randn(3, 28, dtype=torch.float64, requires_grad=True) * .1
        tm = .2
        q = torch.softmax(s/tm, -1)
        loss = original.loss_fn(p, q, kind='reverse_kl')
        logratio = q.log() - p.log()
        torch.testing.assert_close(loss, (q*logratio).sum(-1).mean(), rtol=1e-12, atol=1e-12)
        actual = torch.autograd.grad(loss, s)[0]
        expected = q * (logratio-(q*logratio).sum(-1, keepdim=True)) / (tm*len(p))
        torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-12)
        self.assertGreater(float((original.loss_fn(p, q, kind='kl') - loss).abs()), .01)
        for alias in ('rkl', 'reverse-kl'):
            torch.testing.assert_close(original.loss_fn(p, q, kind=alias), loss)

    def test_zero_at_target(self):
        p = torch.softmax(torch.tensor([[1., -.4, .7]], dtype=torch.float64), -1)
        z = p.log().detach().requires_grad_(True)
        loss = original.loss_fn(p, z.softmax(-1), kind='reverse_kl')
        torch.testing.assert_close(loss, torch.zeros_like(loss), rtol=0, atol=1e-12)
        torch.testing.assert_close(torch.autograd.grad(loss, z)[0], torch.zeros_like(z), rtol=0, atol=1e-12)

    def test_uniform_closed_form_and_fast_path(self):
        for k in (6, 8, 28):
            for tm in (.2, 1.):
                cfg = original.config(world=1, batch=2*k, k=k, epochs=1, kind='reverse_kl')
                cfg.train.advantage_max = 1.
                cfg.train.f_div_model_temperature = tm
                a = torch.linspace(-8., 3., 2*k, dtype=torch.float64)
                kw = dict(distribution_batch_size=2*k)
                terms = original.compute(None, None, a, cfg, force_uniform_model_distribution=True, **kw)
                processed = a.clamp(-5., 5.).reshape(2, k) / 5.
                centered = processed - processed.mean(-1, keepdim=True)
                expected = -centered / (2*k*cfg.train.f_div_target_temperature*tm)
                actual = terms['policy_grad_time']
                torch.testing.assert_close(actual, expected.reshape(1,-1).expand(3,-1)/3, rtol=1e-10, atol=1e-12)
                diagnostic = expected.abs().amax(-1).mean() * 2
                torch.testing.assert_close(terms['effective_w_max'], diagnostic, rtol=1e-10, atol=1e-12)
                score = torch.linspace(-.4,.6,6*k,dtype=torch.float64).reshape(3,2*k)
                full = original.compute(score, score, a, cfg, **kw)
                torch.testing.assert_close(actual, full['policy_grad_time'], rtol=1e-10, atol=1e-12)

    def test_alpha_limit_and_forward_regression(self):
        p = torch.softmax(torch.tensor([[.3,-.6,.9,-.2]],dtype=torch.float64),-1)
        z = torch.zeros_like(p,requires_grad=True)
        q = z.softmax(-1)
        reverse = original.loss_fn(p,q,kind='reverse_kl')
        alpha = original.loss_fn(p,q,kind='alpha',alpha=1.-1e-5)
        gr = torch.autograd.grad(reverse,z,retain_graph=True)[0]
        ga = torch.autograd.grad(alpha,z,retain_graph=True)[0]
        torch.testing.assert_close(ga,gr,rtol=1e-4,atol=1e-5)
        forward = original.loss_fn(p,q,kind='kl')
        torch.testing.assert_close(forward,-(p*q.log()).sum(-1).mean())
        torch.testing.assert_close(torch.autograd.grad(forward,z)[0],q-p,rtol=1e-10,atol=1e-12)

    def test_sharding_float32_zero_signal_and_diagnostics(self):
        for source in ('train_logprob','trajectory_fm'):
            cfg = original.config(world=7,batch=4,k=28,source=source,kind='reverse_kl')
            cfg.train.advantage_max = 1.
            records = [original.samples_for(r,7,cfg) for r in range(7)]
            for r in records:
                r['advantages'] = r['advantages'].float()
                r['trajectory_fm_scores'] = r['trajectory_fm_scores'].float()
            coeffs=[]
            for rank,r in enumerate(records):
                terms,c = original.prepare_cross_rank_terms(original.GatherFixture(records,rank),r,cfg,original.compute)
                self.assertTrue(torch.isfinite(c).all())
                self.assertTrue((c[r['fdiv_group_ids']==0]==0).all())
                coeffs.append(c)
            keys = torch.cat([r['fdiv_group_ids']*28+r['fdiv_candidate_ids'] for r in records])
            # Undo DDP/accumulation/time/group scaling to recover group coefficients.
            group_coeff = torch.cat(coeffs)[keys.argsort()].reshape(-1,28) * 3*2 / (7*cfg.train.gradient_accumulation_steps)
            torch.testing.assert_close(terms['effective_w_max'],group_coeff.abs().amax(-1).mean(),rtol=2e-5,atol=1e-7)

    def test_config_parity(self):
        for benchmark in ('geneval','ocr','pickscore'):
            for mode in ('uniform','trajectory'):
                base=get_config(f'{benchmark}_k28_grad')
                if mode=='trajectory': base.train.f_div_model_source='trajectory_fm'
                for smoke in (False,True):
                    new=base.copy_and_resolve_references()
                    new.train.f_div_kind='reverse_kl'
                    if smoke:
                        new.num_epochs=3
                        new.sample.num_batches_per_epoch=2
                        new.train.num_batches_per_epoch=4
                        new.train.gradient_accumulation_steps=4
                    original.validate_cross_rank_config(new,7)
                    self.assertEqual(new.train.f_div_kind,'reverse_kl')
                    self.assertEqual(new.train.f_div_model_temperature,base.train.f_div_model_temperature)
                    a,b=base.to_dict(),new.to_dict()
                    for d in (a,b):
                        d['train'].pop('f_div_kind')
                    if smoke:
                        for d in (a,b):
                            d.pop('num_epochs');d.pop('swanlab_enabled',None)
                            d['sample'].pop('num_batches_per_epoch')
                            d['train'].pop('num_batches_per_epoch');d['train'].pop('gradient_accumulation_steps')
                    self.assertEqual(a,b)
        with self.assertRaises(KeyError):get_config('typo')

    @unittest.skipIf(Accelerator is None, 'Accelerate is required for the real DDP check')
    def test_actual_seven_rank_ddp(self):
        with tempfile.TemporaryDirectory() as temp:
            mp.spawn(ddp_reverse_worker,args=(7,str(Path(temp,'init')),temp),nprocs=7,join=True)
            errors=[float(p.read_text()) for p in Path(temp).glob('*.txt')]
            self.assertEqual(len(errors),14)
            print('Reverse KL real 7-rank DDP + accumulation + KL/EMA max error:',max(errors),flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    loader=unittest.defaultTestLoader
    suite=unittest.TestSuite([loader.loadTestsFromTestCase(original.CrossRankTests),
                              loader.loadTestsFromTestCase(ReverseKLTests)])
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    sys.exit(not result.wasSuccessful())
