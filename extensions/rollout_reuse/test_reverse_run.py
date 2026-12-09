import ast
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import random
import numpy as np

from build_reverse_train import generate
from rkl_runtime import prune_checkpoints, tree_hash, RKLRuntime
import torch

ROOT=Path(__file__).parent


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__();self.lora_default=torch.nn.Linear(2,1);self.lora_trust=torch.nn.Linear(2,1)
    def save_pretrained(self,path):
        Path(path).mkdir();torch.save(self.state_dict(),Path(path)/'adapter.pt')


class ToyEMA:
    def __init__(self,params):self.ema_parameters=[p.detach().clone()+.1 for p in params]
    def state_dict(self):return {'ema_parameters':self.ema_parameters}
    def load_state_dict(self,d):self.ema_parameters=d['ema_parameters']
    @torch.no_grad()
    def copy_ema_to(self,params,store_temp=False):
        for p,v in zip(params,self.ema_parameters):p.copy_(v)


class ToyAccelerator:
    is_main_process=True;num_processes=1;process_index=0;scaler=None
    def unwrap_model(self,m):return m
    def wait_for_everyone(self):pass


class RuntimeTests(unittest.TestCase):
    def test_packaged_prompt_resources_are_importable(self):
        from flow_grpo.prompts import ASSETS_PATH
        self.assertTrue(ASSETS_PATH.is_dir())

    def test_full_checkpoint_restores_policy_trust_ema_optimizer_scheduler_and_rng(self):
        model=Toy();params=list(model.lora_default.parameters());trust=list(model.lora_trust.parameters())
        opt=torch.optim.AdamW(params,lr=.01)
        model.lora_default(torch.ones(1,2)).square().mean().backward();opt.step();opt.zero_grad()
        scheduler=torch.optim.lr_scheduler.StepLR(opt,step_size=1);scheduler.step()
        ema=ToyEMA(params)
        with tempfile.TemporaryDirectory() as tmp:
            r=RKLRuntime.__new__(RKLRuntime)
            r.root=Path(tmp);r.a=ToyAccelerator();r.model=model;r.params=params;r.trust=trust;r.opt=opt;r.scheduler=scheduler;r.ema=ema
            r.c=SimpleNamespace(rkl_keep_recent=5);r.clock=None;r.stop_reason='manual'
            r.state=dict(step=1,completed_rollouts=1,generated_images=1736,elapsed_seconds=5.,best={})
            before=tree_hash((model.state_dict(),opt.state_dict(),scheduler.state_dict(),ema.state_dict()))
            folder=r.save('stopped')
            expected=(random.random(),float(np.random.rand()),torch.rand(3))
            with torch.no_grad():
                for p in model.parameters():p.add_(4)
                for p in ema.ema_parameters:p.add_(7)
            opt.state.clear();scheduler.last_epoch=123
            state=r.restore(folder)
            actual=(random.random(),float(np.random.rand()),torch.rand(3))
            self.assertEqual(before,tree_hash((model.state_dict(),opt.state_dict(),scheduler.state_dict(),ema.state_dict())))
            self.assertEqual(expected[:2],actual[:2]);torch.testing.assert_close(expected[2],actual[2],rtol=0,atol=0)
            self.assertEqual(state['step'],1)

    def test_loss_and_gradient_formulas_are_unchanged(self):
        source=(ROOT/'original_train.py').read_text();target=generate(source)
        self.assertEqual((ROOT/'train_reverse_kl_pickscore.py').read_text(),target)
        a,b=ast.parse(source),ast.parse(target)
        names={'compute_log_prob_awm','_fdiv_compute_policy_terms','_fdiv_compute_kl_chunk_sum'}
        def formulas(t):return {n.name:ast.dump(n) for n in t.body if isinstance(n,ast.FunctionDef) and n.name in names}
        self.assertEqual(set(formulas(a)),names);self.assertEqual(formulas(a),formulas(b))
        keys={'policy_chunk_coeff','chunk_loss','loss','policy_loss','kl_loss','ema_kl_loss'}
        def losses(t):return sorted(ast.dump(n) for n in ast.walk(t) if isinstance(n,ast.Assign) and any(isinstance(x,ast.Name) and x.id in keys for x in n.targets))
        self.assertEqual(losses(a),losses(b))

    def test_old_best_checkpoint_survives_recent_checkpoint_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for n in range(8):
                p=root/f'step_{n:06d}';p.mkdir();os.utime(p,(n+1,n+1))
            prune_checkpoints(root,5,{'step_000001'})
            self.assertTrue((root/'step_000001').exists())
            self.assertFalse((root/'step_000000').exists())
            self.assertTrue((root/'step_000007').exists())

    def test_tensor_hash_handles_bfloat16_and_scalar_optimizer_state(self):
        x={'state':torch.tensor(1.),'bfloat':torch.ones(2,dtype=torch.bfloat16)}
        self.assertEqual(tree_hash(x),tree_hash({k:v.clone() for k,v in x.items()}))

    def test_direction_config_matches_forward_except_run_controls(self):
        from config.reproduce import get_config
        r=get_config('pickscore_k28_reverse_kl');f=get_config('pickscore_k28_grad')
        rd,fd=r.to_dict(),f.to_dict()
        self.assertEqual(rd['train']['f_div_kind'],'reverse_kl')
        rd['train']['f_div_kind']='kl'
        allowed={'run_name','num_epochs','logdir','save_dir','save_freq','swanlab_group','dataset'}
        for k,v in fd.items():
            if k not in allowed:self.assertEqual(rd[k],v,k)
        self.assertEqual(r.rkl_max_updates,200);self.assertEqual(r.num_epochs,202)
        self.assertEqual(r.sample.num_batches_per_epoch*4*7,1736)
        self.assertEqual(r.train.num_batches_per_epoch,r.train.gradient_accumulation_steps)


if __name__=='__main__':unittest.main()
