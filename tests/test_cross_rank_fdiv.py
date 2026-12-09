"""CPU-only checks of production coefficients, sharding, and real DDP backward.

Loads numerical helpers from the trainer AST without importing diffusion models.
Run with: python tests/test_cross_rank_fdiv.py
"""
import ast
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils.data import Sampler, DataLoader
import sys
import os
try:
    from accelerate import Accelerator
except ImportError:
    Accelerator = None

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / 'scripts/train_sd3_awm_f_divergence.py').exists():
    ROOT = Path(__file__).resolve().parent  # staging layout
sys.path.insert(0, str(ROOT))
try:
    from flow_grpo.cross_rank_fdiv import candidate_layout, validate_cross_rank_config, prepare_cross_rank_terms
except ModuleNotFoundError:
    from cross_rank_fdiv import candidate_layout, validate_cross_rank_config, prepare_cross_rank_terms
trainer = ROOT / 'scripts/train_sd3_awm_f_divergence.py'
if not trainer.exists(): trainer = ROOT / 'train_sd3_awm_f_divergence.py'
names = {'DistributedKRepeatSampler', '_fdiv_get_attr', '_fdiv_get_group_size',
         '_fdiv_get_model_source', '_fdiv_safe_probs', '_fdiv_build_target_distribution',
         '_fdiv_entropy', '_fdiv_compute_loss', '_fdiv_compute_policy_terms'}
tree = ast.parse(trainer.read_text())
namespace = dict(torch=torch, Sampler=Sampler)
exec(compile(ast.Module(body=[n for n in tree.body if getattr(n, 'name', '') in names], type_ignores=[]), str(trainer), 'exec'), namespace)
compute = namespace['_fdiv_compute_policy_terms']
loss_fn = namespace['_fdiv_compute_loss']


def config(world=2, batch=4, k=8, epochs=2, train_batch=2, source='train_logprob', kind='kl'):
    steps = batch * epochs // train_batch
    return SimpleNamespace(
        sample=SimpleNamespace(train_batch_size=batch, num_image_per_prompt=k, num_batches_per_epoch=epochs),
        train=SimpleNamespace(batch_size=train_batch, num_batches_per_epoch=steps, gradient_accumulation_steps=steps,
            train_timesteps=3, off_policy=False, adv_clip_max=5.0, advantage_max=None,
            f_div_kind=kind, f_div_alpha=0.5, f_div_target_temperature=1.0, f_div_model_temperature=0.2,
            f_div_eps=1e-8, f_div_baseline='old', f_div_target_logit_clip=8., f_div_model_logit_clip=16.,
            f_div_zero_signal_mask=True, f_div_skip_uniform_forward=True, f_div_model_source=source,
            f_div_trajectory_score_normalization='zscore', f_div_trajectory_q_power=0.2, f_div_trajectory_q_rho=0.7))


def samples_for(rank, world, cfg):
    batch=cfg.sample.train_batch_size; k=cfg.sample.num_image_per_prompt
    ids=[candidate_layout(i,rank,world,batch,k,'cpu') for i in range(cfg.sample.num_batches_per_epoch)]
    gids=torch.cat([x[0] for x in ids]); cids=torch.cat([x[1] for x in ids]); keys=gids*k+cids
    adv=torch.sin(keys.double()*0.7)
    adv[gids==0]=0  # zero-signal group must not update the model
    # Deliberately use the same prompt in different groups; IDs retain fixed K.
    prompts=torch.zeros((len(keys),4),dtype=torch.long)
    return dict(fdiv_group_ids=gids, fdiv_candidate_ids=cids, prompt_ids=prompts,
        advantages=adv[:,None], trajectory_fm_scores=torch.cos(keys.double()*0.31)*3)


class GatherFixture:
    def __init__(self, records, rank):
        self.records=records; self.process_index=rank; self.num_processes=len(records)
    def gather(self, x):
        local=self.records[self.process_index]
        for key,value in local.items():
            if x.data_ptr()==value.data_ptr():
                return torch.cat([r[key][:,0] if x.ndim==1 and r[key].ndim==2 else r[key] for r in self.records])
        raise AssertionError('unexpected gather input')


def reference_gradient(records, cfg, features):
    k=cfg.sample.num_image_per_prompt
    keys=torch.cat([r['fdiv_group_ids']*k+r['fdiv_candidate_ids'] for r in records]); order=keys.argsort()
    adv=torch.cat([r['advantages'][:,0] for r in records])[order].reshape(-1,k)
    adv=adv.clamp(-cfg.train.adv_clip_max,cfg.train.adv_clip_max)
    if cfg.train.advantage_max is not None: adv=adv/cfg.train.adv_clip_max*cfg.train.advantage_max
    target_logits=((adv-adv.mean(-1,keepdim=True))/cfg.train.f_div_target_temperature).clamp(-8,8)
    if cfg.train.f_div_model_source=='trajectory_fm':
        scores=torch.cat([r['trajectory_fm_scores'] for r in records])[order].reshape(-1,k)
        centered=scores-scores.mean(-1,keepdim=True)
        normalization=cfg.train.f_div_trajectory_score_normalization
        scores=(centered/scores.std(-1,keepdim=True,unbiased=False).clamp_min(1e-8) if normalization=='zscore' else
                centered if normalization=='center' else scores)
        prior=scores.clamp(-4,4)*cfg.train.f_div_trajectory_q_power/cfg.train.f_div_model_temperature
    else: prior=torch.zeros_like(adv)
    w=torch.zeros(features.shape[-1],dtype=torch.float64,requires_grad=True)
    per_candidate=(features@w).mean(0).reshape(-1,k)
    q=torch.softmax((prior+per_candidate/cfg.train.f_div_model_temperature).clamp(-16,16),-1)
    if cfg.train.f_div_model_source=='trajectory_fm':
        rho=cfg.train.f_div_trajectory_q_rho
        q=rho*q+(1-rho)/k
        p=torch.softmax(q.detach().clamp_min(1e-8).log()+target_logits,-1)
    else: p=torch.softmax(target_logits,-1)
    # Mask only the gradient, retaining original diagnostic loss semantics.
    losses=[]
    for i in range(len(adv)):
        loss=loss_fn(p[i:i+1],q[i:i+1],kind=cfg.train.f_div_kind,alpha=.5,eps=1e-8)
        losses.append(loss if adv[i].abs().sum()>1e-8 else loss.detach()+w.sum()*0)
    loss=torch.stack(losses).mean()
    grad=torch.autograd.grad(loss,w)[0]
    return grad,p.detach(),q.detach()


def ddp_worker(rank, world, init_path, result_dir):
    torch.set_num_threads(1)
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(world), LOCAL_RANK=str(rank), LOCAL_WORLD_SIZE=str(world), OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    dist.init_process_group('gloo',init_method='file://'+init_path,rank=rank,world_size=world)
    for source in ('train_logprob','trajectory_fm'):
        cfg=config(world=world); samples=samples_for(rank,world,cfg)
        accelerator=Accelerator(cpu=True, gradient_accumulation_steps=cfg.train.gradient_accumulation_steps)
        terms,coeff=prepare_cross_rank_terms(accelerator,samples,cfg,compute)
        records=[samples_for(r,world,cfg) for r in range(world)]
        count=world*cfg.sample.train_batch_size*cfg.sample.num_batches_per_epoch
        features=torch.sin(torch.arange(cfg.train.train_timesteps*count*3,dtype=torch.float64).reshape(cfg.train.train_timesteps,count,3)*.13)
        expected,p,q=reference_gradient(records,cfg,features)
        torch.testing.assert_close(terms['target_distribution'],p,rtol=1e-10,atol=1e-10)
        torch.testing.assert_close(terms['model_distribution'],q,rtol=1e-10,atol=1e-10)
        model=accelerator.prepare(torch.nn.Linear(3,1,bias=False).double())
        with torch.no_grad(): model.module.weight.zero_()
        keys=samples['fdiv_group_ids']*cfg.sample.num_image_per_prompt+samples['fdiv_candidate_ids']
        # Different rank-local shuffle; coefficients must follow each candidate.
        perm=torch.randperm(len(keys),generator=torch.Generator().manual_seed(100+rank))
        b=cfg.train.batch_size; accumulation=cfg.train.gradient_accumulation_steps
        for i in range(accumulation):
            selected=perm[i*b:(i+1)*b]; x=features[:,keys[selected]]
            # Includes AWM's reference-model and EMA mean-squared regularizers.
            with accelerator.accumulate(model):
                # Exercise both full-batch and per-candidate chunk backward.
                micro = b if source == 'train_logprob' else 1
                for start in range(0,b,micro):
                    end=min(start+micro,b)
                    output=model(x[:,start:end]).squeeze(-1)
                    reference=torch.full_like(output,.1); ema=torch.full_like(output,-.05)
                    kl=(.003*(output-reference).square().sum()+1.0*(output-ema).square().sum())/(cfg.train.train_timesteps*b)
                    policy=(output*coeff[selected[start:end]].unsqueeze(0)).sum()
                    accelerator.backward(policy+kl)
        assert accelerator.sync_gradients
        w=torch.zeros(3,dtype=torch.float64,requires_grad=True)
        out=features@w
        kl=.003*(out-.1).square().mean()+(out+.05).square().mean()
        expected=expected+torch.autograd.grad(kl,w)[0]
        actual=model.module.weight.grad[0]
        torch.testing.assert_close(actual,expected,rtol=1e-9,atol=1e-10)
        Path(result_dir,f'{rank}_{source}.txt').write_text(str((actual-expected).abs().max().item()))
    dist.destroy_process_group()


class CrossRankTests(unittest.TestCase):
    def test_layout_and_coefficients(self):
        for world,batch,k,epochs in [(1,8,8,2),(2,4,8,3),(3,8,6,2),(7,4,28,2)]:
            for source in ('train_logprob','trajectory_fm'):
                for kind in ('kl','js','alpha'):
                    cfg=config(world,batch,k,epochs,2,source,kind)
                    records=[samples_for(r,world,cfg) for r in range(world)]
                    count=world*batch*epochs
                    x=torch.sin(torch.arange(3*count*2,dtype=torch.float64).reshape(3,count,2)*.17)
                    expected,p,q=reference_gradient(records,cfg,x)
                    grads=[]
                    for rank,record in enumerate(records):
                        terms,c=prepare_cross_rank_terms(GatherFixture(records,rank),record,cfg,compute)
                        torch.testing.assert_close(terms['target_distribution'],p,rtol=1e-10,atol=1e-10)
                        torch.testing.assert_close(terms['model_distribution'],q,rtol=1e-10,atol=1e-10)
                        keys=record['fdiv_group_ids']*k+record['fdiv_candidate_ids']
                        grad=(x[:,keys]*c[None,:,None]).sum((0,1))/cfg.train.gradient_accumulation_steps
                        grads.append(grad)
                    torch.testing.assert_close(torch.stack(grads).mean(0),expected,rtol=1e-9,atol=1e-10)
    def test_float32_trajectory_and_uniform(self):
        for source in ('train_logprob', 'trajectory_fm'):
            cfg=config(world=7,batch=4,k=28,source=source)
            records=[samples_for(r,7,cfg) for r in range(7)]
            for record in records:
                record['advantages']=record['advantages'].float()
                record['trajectory_fm_scores']=record['trajectory_fm_scores'].float()
            for rank,record in enumerate(records):
                terms,coeff=prepare_cross_rank_terms(GatherFixture(records,rank),record,cfg,compute)
                self.assertTrue(torch.isfinite(coeff).all())
                torch.testing.assert_close(terms['target_distribution'].sum(-1),torch.ones(2),rtol=1e-6,atol=1e-6)
                torch.testing.assert_close(terms['model_distribution'].sum(-1),torch.ones(2,dtype=terms['model_distribution'].dtype),rtol=1e-6,atol=1e-6)
                self.assertTrue((coeff[record['fdiv_group_ids']==0]==0).all())
    def test_trajectory_variants(self):
        for normalization in ('center','zscore','none'):
            for rho,power in ((.1,1.),(1.,.2),(0.,0.)):
                cfg=config(source='trajectory_fm')
                cfg.train.f_div_trajectory_score_normalization=normalization
                cfg.train.f_div_trajectory_q_rho=rho
                cfg.train.f_div_trajectory_q_power=power
                records=[samples_for(r,2,cfg) for r in range(2)]
                x=torch.cos(torch.arange(3*16*2,dtype=torch.float64).reshape(3,16,2)*.1)
                expected,p,q=reference_gradient(records,cfg,x)
                grads=[]
                for rank,record in enumerate(records):
                    terms,c=prepare_cross_rank_terms(GatherFixture(records,rank),record,cfg,compute)
                    torch.testing.assert_close(terms['target_distribution'],p,rtol=1e-10,atol=1e-10)
                    torch.testing.assert_close(terms['model_distribution'],q,rtol=1e-10,atol=1e-10)
                    keys=record['fdiv_group_ids']*8+record['fdiv_candidate_ids']
                    grads.append((x[:,keys]*c[None,:,None]).sum((0,1))/cfg.train.gradient_accumulation_steps)
                torch.testing.assert_close(torch.stack(grads).mean(0),expected,rtol=1e-9,atol=1e-10)
    def test_sampler(self):
        sampler=namespace['DistributedKRepeatSampler']
        for world,batch,k in [(7,4,28),(3,8,6)]:
            ss=[sampler(list(range(100)),batch,k,world,r,cross_rank_groups=True) for r in range(world)]
            its=[iter(s) for s in ss]
            for epoch in (2,9):
                for s in ss:s.set_epoch(epoch)
                actual=torch.tensor([next(it) for it in its]).flatten().reshape(-1,k)
                self.assertTrue(torch.equal(actual,actual[:,:1].expand_as(actual)))
        with self.assertRaises(ValueError):sampler(list(range(100)),4,28,7,0)
    def test_dataloader_epoch_no_prefetch(self):
        sampler=namespace['DistributedKRepeatSampler'](list(range(100)),4,28,7,0,cross_rank_groups=True)
        it=iter(DataLoader(list(range(100)),batch_sampler=sampler,num_workers=0))
        for epoch in range(4):
            sampler.set_epoch(epoch)
            batch=next(it)
            standalone=namespace['DistributedKRepeatSampler'](list(range(100)),4,28,7,0,cross_rank_groups=True)
            standalone.set_epoch(epoch)
            self.assertEqual(batch.tolist(),next(iter(standalone)))
    def test_invalid_metadata_and_config(self):
        cfg=config(); records=[samples_for(r,2,cfg) for r in range(2)]
        records[1]['fdiv_candidate_ids'][0]=records[0]['fdiv_candidate_ids'][0]
        with self.assertRaises(ValueError):prepare_cross_rank_terms(GatherFixture(records,0),records[0],cfg,compute)
        records=[samples_for(r,2,cfg) for r in range(2)];records[1]['prompt_ids'][0,0]=9
        with self.assertRaises(ValueError):prepare_cross_rank_terms(GatherFixture(records,0),records[0],cfg,compute)
        cfg.train.off_policy=True
        with self.assertRaises(ValueError):validate_cross_rank_config(cfg,2)
        cfg.train.off_policy=False;cfg.train.gradient_accumulation_steps=1
        with self.assertRaises(ValueError):validate_cross_rank_config(cfg,2)
    @unittest.skipIf(Accelerator is None, 'Accelerate is required for the real DDP check')
    def test_actual_ddp(self):
        with tempfile.TemporaryDirectory() as temp:
            mp.spawn(ddp_worker,args=(2,str(Path(temp,'init')),temp),nprocs=2,join=True)
            errors=[float(p.read_text()) for p in Path(temp).glob('*.txt')]
            self.assertEqual(len(errors),4)
            print('Real 2-rank Accelerate/DDP + accumulation + KL/EMA max error:',max(errors),flush=True)


if __name__=='__main__':unittest.main(verbosity=2)
