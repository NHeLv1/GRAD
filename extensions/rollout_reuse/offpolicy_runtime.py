"""Full checkpoints and numerical evidence for two-update off-policy runs."""
import json
import random
from pathlib import Path
import numpy as np
import torch
from rkl_runtime import RKLRuntime,tree_hash,lora_state,RKLStop


class OffPolicyRuntime(RKLRuntime):
    def __init__(self,*args,**kw):
        self.q_reports=[];self.behavior_digest=None
        super().__init__(*args,**kw)
    def log(self,data,step=None):
        if 'config/reverse_kl' in data:
            data={**data,'config/reverse_kl':0,'config/off_policy':1,'config/updates_per_rollout':2}
            data['config/global_images_per_rollout']=data['config/global_images_per_update']
            data['config/global_images_per_update']/=2
        return super().log(data,step)
    def before_update(self,inner,terms):
        self.check_stop()
        if self.state['step']>=self.c.rkl_max_updates:raise RKLStop('max_updates')
        digest=tree_hash(self.trust)
        if inner==0:self.behavior_digest=digest
        assert digest==self.behavior_digest,'Behavior policy changed inside a rollout'
        q=terms['model_distribution'];tv=(q-1/q.shape[-1]).abs().sum(-1).mean()/2
        self.q_reports.append(float(tv))
        self.log({'offpolicy/inner_update':inner+1,'offpolicy/q_uniform_tv':float(tv),
                  'offpolicy/behavior_log_ratio_abs_mean':float(terms['behavior_log_ratio_abs_mean']),
                  'offpolicy/behavior_frozen':1,'f_div_fast_uniform_q':0,
                  'f_div_cross_rank_groups':1,'f_div_global_group_size':int(q.shape[-1]),
                  'f_div_global_group_count':int(q.shape[0])})
    def after_pass(self):
        assert tree_hash(self.trust)==self.behavior_digest,'Behavior policy was updated before rollout reuse ended'
    def end(self,epoch,step):
        super().end(epoch,step)
        if step==2:self.save('first_rollout')
    def finish(self):
        super().finish()
        if self.c.offpolicy_smoke and not self.stop_reason:
            assert self.state['step']==2 and self.state['completed_rollouts']==1
            assert self.state['generated_images']==56 and len(self.q_reports)==2
            assert self.q_reports[1]>1e-8,'Second update still used uniform Q'
            folder=self.root/'checkpoints'/json.loads((self.root/'checkpoints/latest.json').read_text())['path']
            before=tree_hash((lora_state(self.host()),self.opt.state_dict(),self.scheduler.state_dict(),self.ema.state_dict()))
            expected=(random.random(),float(np.random.rand()),torch.rand(3),torch.rand(3,device=self.a.device))
            with torch.no_grad():
                for p in self.params:p.add_(1)
                for p in self.trust:p.add_(2)
                for p in self.ema.ema_parameters:p.add_(3)
                for state in self.opt.state.values():
                    if 'exp_avg' in state:state['exp_avg'].add_(4)
            self.scheduler.last_epoch+=9
            self.restore(folder)
            after=tree_hash((lora_state(self.host()),self.opt.state_dict(),self.scheduler.state_dict(),self.ema.state_dict()))
            actual=(random.random(),float(np.random.rand()),torch.rand(3),torch.rand(3,device=self.a.device))
            assert before==after and actual[:2]==expected[:2]
            for a,b in zip(actual[2:],expected[2:]):torch.testing.assert_close(a,b,rtol=0,atol=0)
            self.assert_sync()
            if self.a.is_main_process:
                (self.root/'SMOKE_PASSED.json').write_text(json.dumps(dict(passed=True,updates=2,global_images=56,
                    k=28,ranks=self.a.num_processes,divergence='kl',mixed_precision='bf16',checkpoint_restore=True,
                    q_uniform_tv=self.q_reports,behavior_frozen=True,max_grad=self.max_grad))+'\n')
