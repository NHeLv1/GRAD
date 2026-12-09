"""Numerical loss preservation and real seven-rank two-update equivalence."""
import ast
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
try:
    from accelerate import Accelerator
except ImportError:
    Accelerator = None
from offpolicy_groups import candidate_layout,validate_layout,prepare_dynamic_terms

ROOT=Path(__file__).parent
NAMES={'_fdiv_get_attr','_fdiv_get_group_size','_fdiv_get_model_source','_fdiv_safe_probs',
       '_fdiv_build_target_distribution','_fdiv_entropy','_fdiv_compute_loss','_fdiv_compute_policy_terms'}
tree=ast.parse((ROOT/'original_train.py').read_text());ns={'torch':torch}
exec(compile(ast.Module(body=[n for n in tree.body if getattr(n,'name','') in NAMES],type_ignores=[]),'original_train.py','exec'),ns)
compute=ns['_fdiv_compute_policy_terms'];loss_fn=ns['_fdiv_compute_loss']


def config(kind='kl'):
    return NS(sample=NS(train_batch_size=4,num_image_per_prompt=28,num_batches_per_epoch=2),
        train=NS(off_policy=True,num_inner_epochs=2,f_div_model_source='train_logprob',f_div_baseline='old',
        f_div_skip_uniform_forward=False,batch_size=2,num_batches_per_epoch=4,gradient_accumulation_steps=4,
        train_timesteps=3,adv_clip_max=5.,advantage_max=1.,f_div_kind=kind,f_div_model_temperature=.2,
        f_div_target_temperature=1.,f_div_eps=1e-8,f_div_zero_signal_mask=True))


def record(rank, world=7):
    ids=[candidate_layout(i,rank,world,4,28,'cpu') for i in range(2)]
    gids=torch.cat([x[0] for x in ids]);cids=torch.cat([x[1] for x in ids]);keys=gids*28+cids
    return dict(fdiv_group_ids=gids,fdiv_candidate_ids=cids,prompt_ids=gids[:,None].expand(-1,3),
                advantages=torch.sin(keys.double()*.41)[:,None])


def worker(rank,world,path,out):
    torch.set_num_threads(1)
    os.environ.update(RANK=str(rank),WORLD_SIZE=str(world),LOCAL_RANK=str(rank),LOCAL_WORLD_SIZE=str(world),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    dist.init_process_group('gloo',init_method='file://'+path,rank=rank,world_size=world)
    c=config();a=Accelerator(cpu=True,gradient_accumulation_steps=4)
    model=a.prepare(torch.nn.Linear(3,1,bias=False).double())
    with torch.no_grad():model.module.weight.copy_(torch.tensor([[.04,-.07,.03]],dtype=torch.float64))
    opt=torch.optim.SGD(model.parameters(),lr=.05)
    ref=torch.tensor([.04,-.07,.03],dtype=torch.float64)
    features=torch.sin(torch.arange(3*56*3,dtype=torch.float64).reshape(56,3,3)*.07)
    r=record(rank);keys=r['fdiv_group_ids']*28+r['fdiv_candidate_ids']
    perm=torch.randperm(8,generator=torch.Generator().manual_seed(300+rank))
    r={k:v[perm] for k,v in r.items()};keys=keys[perm]
    validate_layout(a,r,c)
    behavior=(features@ref).detach();r['behavior_log_probs']=behavior[keys].clone()
    frozen=r['behavior_log_probs'].clone();errors=[];q_tvs=[]
    for inner in range(2):
        r['current_log_probs']=(features[keys]@model.module.weight.detach()[0]).detach()
        terms,coeff=prepare_dynamic_terms(a,r,c,compute)
        q_tvs.append(float((terms['model_distribution']-1/28).abs().mean()))
        adv=torch.sin(torch.arange(56,dtype=torch.float64)*.41).clamp(-5,5)/5
        p=torch.softmax(adv.reshape(2,28)-adv.reshape(2,28).mean(-1,keepdim=True),-1)
        w=ref.clone().requires_grad_()
        logits=((features@w).mean(-1)-behavior.mean(-1)).reshape(2,28)/.2
        q=torch.softmax(logits.clamp(-16,16),-1)
        target_loss=loss_fn(p,q,kind='kl',alpha=.5,eps=1e-8)
        # Include both original regularizers in the equivalence test.
        score=features@w
        target_loss=target_loss+.003*(score-.1).square().mean()+1.0*(score+.05).square().mean()
        expected=torch.autograd.grad(target_loss,w)[0]
        for i in range(4):
            ids=slice(i*2,(i+1)*2);x=features[keys[ids]]
            with a.accumulate(model):
                score=model(x).squeeze(-1)
                value=(score*coeff[ids]).sum()+.003*(score-.1).square().mean()+(score+.05).square().mean()
                a.backward(value)
        assert a.sync_gradients
        actual=model.module.weight.grad[0].clone()
        torch.testing.assert_close(actual,expected,rtol=1e-9,atol=1e-10)
        errors.append(float((actual-expected).abs().max()))
        opt.step();opt.zero_grad();ref=ref-.05*expected
        torch.testing.assert_close(model.module.weight[0],ref,rtol=1e-9,atol=1e-10)
        torch.testing.assert_close(r['behavior_log_probs'],frozen,rtol=0,atol=0)
    assert q_tvs[0]<1e-12 and q_tvs[1]>1e-8
    Path(out,f'{rank}.json').write_text(__import__('json').dumps(dict(errors=errors,q_tvs=q_tvs)))
    dist.destroy_process_group()


class Tests(unittest.TestCase):
    def test_generated_math_is_identical(self):
        from build_offpolicy_train import generate
        source=(ROOT/'train_reverse_kl_pickscore.py').read_text();target=generate(source)
        self.assertEqual(target,(ROOT/'train_offpolicy_pickscore.py').read_text())
        names=NAMES|{'compute_log_prob_awm','_fdiv_compute_kl_chunk_sum'}
        def functions(s):return {n.name:ast.dump(n) for n in ast.parse(s).body if getattr(n,'name','') in names}
        self.assertEqual(functions(source),functions(target))
    def test_configuration_and_budget(self):
        from config.reproduce import get_config
        c=get_config('pickscore_k28_reuse2')
        self.assertEqual(c.rkl_max_updates,200);self.assertEqual(c.num_epochs,102)
        self.assertEqual(c.sample.num_batches_per_epoch*28,1736)
        self.assertTrue(c.train.off_policy);self.assertFalse(c.train.f_div_skip_uniform_forward)
        self.assertEqual(c.train.num_inner_epochs,2);self.assertEqual(c.train.f_div_kind,'kl')
    @unittest.skipIf(Accelerator is None, 'Accelerate is required for the real DDP check')
    def test_actual_seven_rank_two_updates(self):
        with tempfile.TemporaryDirectory() as tmp:
            mp.spawn(worker,args=(7,str(Path(tmp,'init')),tmp),nprocs=7,join=True)
            import json
            data=[json.loads(p.read_text()) for p in Path(tmp).glob('*.json')]
            self.assertEqual(len(data),7)
            print('Seven-rank two-update max gradient error',max(max(d['errors']) for d in data),flush=True)


if __name__=='__main__':unittest.main(verbosity=2)
