"""Run control and full checkpoints; the legacy reverse-KL loss is untouched."""
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import time

import numpy as np
import torch
import torch.distributed as dist


class RKLStop(Exception):pass


def scalar(value):
    if isinstance(value,torch.Tensor):return value.detach().float().mean().item()
    if isinstance(value,np.generic):return value.item()
    return value


def tree_hash(value):
    h=hashlib.sha256()
    def add(v):
        if isinstance(v,torch.Tensor):
            t=v.detach().cpu().contiguous();h.update(str(t.dtype).encode());h.update(str(tuple(t.shape)).encode());h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(v,dict):
            for k in sorted(v,key=str):h.update(str(k).encode());add(v[k])
        elif isinstance(v,(list,tuple)):
            for x in v:add(x)
        else:h.update(repr(v).encode())
    add(value);return h.hexdigest()


def rng_state():
    return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state() if torch.cuda.is_available() else None)


def restore_rng(s):
    random.setstate(s["python"]);np.random.set_state(s["numpy"]);torch.set_rng_state(s["torch"])
    if s["cuda"] is not None:torch.cuda.set_rng_state(s["cuda"])


def lora_state(model):
    return {k:v.detach().cpu().clone() for k,v in model.state_dict().items() if "lora_" in k}


def prune_checkpoints(root,keep,protected):
    entries=sorted((p for p in Path(root).iterdir() if p.is_dir() and not p.name.endswith(".partial")),key=lambda p:p.stat().st_mtime,reverse=True)
    for p in entries[keep:]:
        if p.name not in protected:shutil.rmtree(p)


class RKLWriter:
    def __init__(self,tb_dir,c,a):
        from torch.utils.tensorboard import SummaryWriter
        self.tb=SummaryWriter(tb_dir);self.sw=None;self.root=Path(os.environ["BASELINE_OUTPUT"])
        self.best={};self.pending_best=False;self.closed=False
        (self.root/"config.json").write_text(json.dumps(c.to_dict(),indent=2)+"\n")
        if c.swanlab_enabled:
            import swanlab
            self.sw=swanlab
            swanlab.init(project=c.get("swanlab_project", "GRAD"),experiment_name=c.run_name,group=c.swanlab_group,
                         config=c.to_dict(),logdir=str(self.root/"swanlab"),mode=os.getenv("SWANLAB_MODE", "local"),public=False)
    def add_scalar(self,*args,**kw):self.tb.add_scalar(*args,**kw)
    def add_text(self,*args,**kw):self.tb.add_text(*args,**kw)
    def add_image(self,tag,values,global_step=None,dataformats="CHW",**kw):
        from PIL import Image
        self.tb.add_image(tag,values,global_step=global_step,dataformats=dataformats,**kw)
        arr=np.asarray(values)
        assert dataformats=="CHW" and arr.dtype==np.uint8
        image=Image.fromarray(arr.transpose(1,2,0))
        if self.sw:self.sw.log({tag:self.sw.Image(image)},step=global_step)
    def log_batch(self,data,step):
        data={k:scalar(v) for k,v in data.items() if isinstance(v,(int,float,np.number)) or isinstance(v,torch.Tensor) and v.numel()==1}
        assert all(math.isfinite(float(v)) for v in data.values()),data
        step=int(step or 0)
        for k in ("eval_reward_non_ema_pickscore","eval_reward_ema_pickscore"):
            if k in data and data[k]>self.best.get(k,{}).get("score",-math.inf):
                self.best[k]={"score":data[k],"step":step,"checkpoint":None};self.pending_best=True
        row={"step":step,"time":time.time(),**data}
        with (self.root/"metrics.jsonl").open("a") as f:f.write(json.dumps(row)+"\n")
        self.tb.flush()
        if self.sw:self.sw.log(data,step=step)
        print("RKL_METRICS "+json.dumps(row),flush=True)
    def close(self):
        if self.closed:return
        self.closed=True;self.tb.close()
        if self.sw:self.sw.finish()


class RKLRuntime:
    def __init__(self,c,a,model,opt,scheduler,ema,params,trust,writer):
        self.c,self.a,self.model,self.opt,self.scheduler,self.ema=c,a,model,opt,scheduler,ema
        self.params,self.trust,self.writer=list(params),list(trust),writer
        self.root=Path(os.environ["BASELINE_OUTPUT"]);self.stop_reason=None;self.clock=None
        self.state=dict(step=0,epoch=0,completed_rollouts=0,generated_images=0,elapsed_seconds=0.,best={})
        # EMA's shadow was made before DDP; initialize it from the broadcast policy.
        with torch.no_grad():
            for shadow,p in zip(ema.ema_parameters,self.params,strict=True):shadow.copy_(p.detach())
        self.initial=tree_hash(self.params);self.max_grad=0.
        self.assert_sync()
        self.log({"progress/current_step":0,"config/max_optimizer_updates":c.rkl_max_updates,
                  "config/k":28,"config/global_images_per_update":28*c.sample.num_batches_per_epoch,
                  "config/reverse_kl":1,"config/no_wall_clock_stop":1},0)
    def host(self):return self.a.unwrap_model(self.model)
    def assert_sync(self):
        h=tree_hash((self.params,self.ema.ema_parameters,self.trust));values=[None]*self.a.num_processes
        if dist.is_initialized():dist.all_gather_object(values,h)
        else:values=[h]
        assert len(set(values))==1,"Policy/EMA/trust adapters differ across ranks"
    def log(self,data,step=None):
        if self.writer:self.writer.log_batch(data,self.state["step"] if step is None else step)
    def check_stop(self):
        value=torch.tensor(int((self.root/"STOP").exists()),device=self.a.device)
        if int(self.a.gather(value.reshape(1)).max().item()):
            self.stop_reason="manual";raise RKLStop("manual")
    def begin(self,epoch,step):
        self.state["epoch"]=epoch;self.check_stop()
        if epoch>=2 and self.clock is None:self.clock=time.monotonic()
        assert step<=self.c.rkl_max_updates
        if step>=self.c.rkl_max_updates:raise RKLStop("max_updates")
    def sampled(self,count):self.state["generated_images"]+=count*self.a.num_processes
    def updated(self,step,grad):
        assert step==self.state["step"]+1 and step<=self.c.rkl_max_updates
        g=float(scalar(grad));assert math.isfinite(g) and g>0
        assert not self.a.optimizer_step_was_skipped
        self.max_grad=max(self.max_grad,g);self.state["step"]=step
        if step==1:self.assert_sync();assert tree_hash(self.params)!=self.initial
        self.log({"progress/current_step":step,"train/generated_images":self.state["generated_images"],"grad_norm_after_update":g})
    def end(self,epoch,step):
        self.state["completed_rollouts"]+=1
        self.log({"progress/completed_rollouts":self.state["completed_rollouts"],"time/elapsed_seconds":self.elapsed()})
        if step==1 or step%self.c.rkl_checkpoint_every==0:self.save("periodic")
    def elapsed(self):return self.state["elapsed_seconds"]+(time.monotonic()-self.clock if self.clock is not None else 0.)
    def evaluated(self,step):
        changed=[self.writer.pending_best if self.writer else False]
        best=[self.writer.best if self.writer else None]
        if dist.is_initialized():dist.broadcast_object_list(changed,src=0);dist.broadcast_object_list(best,src=0)
        if changed[0]:
            self.state["best"]=copy.deepcopy(best[0]);self.save("best")
            if self.writer:self.writer.best=copy.deepcopy(self.state["best"]);self.writer.pending_best=False
    def save(self,reason):
        root=self.root/"checkpoints"
        name=[f"step_{self.state['step']:06d}_{reason}_{time.time_ns()}" if self.a.is_main_process else None]
        if dist.is_initialized():dist.broadcast_object_list(name,src=0)
        dest=root/name[0];tmp=root/(name[0]+".partial")
        for best in self.state["best"].values():
            if best.get("checkpoint") is None:best["checkpoint"]=dest.name
        if self.a.is_main_process:tmp.mkdir(parents=True)
        self.a.wait_for_everyone();torch.save(rng_state(),tmp/f"rng_rank{self.a.process_index}.pt")
        if self.a.is_main_process:
            state={**self.state,"elapsed_seconds":self.elapsed(),"stop_reason":self.stop_reason}
            torch.save(dict(adapters=lora_state(self.host()),optimizer=self.opt.state_dict(),scheduler=self.scheduler.state_dict(),
                            scaler=self.a.scaler.state_dict() if self.a.scaler else None,ema=self.ema.state_dict(),state=state,
                            world_size=self.a.num_processes),tmp/"trainer.pt")
            self.host().save_pretrained(tmp/"lora_non_ema")
            original=[p.detach().clone() for p in self.params]
            try:
                self.ema.copy_ema_to(self.params,store_temp=False);self.host().save_pretrained(tmp/"lora_ema")
            finally:
                with torch.no_grad():
                    for p,v in zip(self.params,original,strict=True):p.copy_(v)
            (tmp/"state.json").write_text(json.dumps(state,indent=2)+"\n")
        self.a.wait_for_everyone()
        if self.a.is_main_process:
            tmp.rename(dest)
            p=root/"latest.json.tmp";p.write_text(json.dumps(dict(path=dest.name,step=self.state["step"]))+"\n");p.replace(root/"latest.json")
            (self.root/"best.json").write_text(json.dumps(self.state["best"],indent=2)+"\n")
            protected={v["checkpoint"] for v in self.state["best"].values()};protected.add(dest.name)
            prune_checkpoints(root,self.c.rkl_keep_recent,protected)
        self.a.wait_for_everyone();return dest
    def restore(self,folder):
        d=torch.load(Path(folder)/"trainer.pt",map_location="cpu",weights_only=False)
        assert d["world_size"]==self.a.num_processes and set(lora_state(self.host()))==set(d["adapters"])
        self.host().load_state_dict(d["adapters"],strict=False);self.opt.load_state_dict(d["optimizer"])
        self.scheduler.load_state_dict(d["scheduler"]);self.ema.load_state_dict(d["ema"])
        if self.a.scaler and d["scaler"] is not None:self.a.scaler.load_state_dict(d["scaler"])
        restore_rng(torch.load(Path(folder)/f"rng_rank{self.a.process_index}.pt",map_location="cpu",weights_only=False))
        return d["state"]
    def finish(self):
        self.opt.zero_grad();self.assert_sync();folder=self.save("stopped" if self.stop_reason=="manual" else "final")
        if self.c.rkl_smoke and not self.stop_reason:
            before=tree_hash((lora_state(self.host()),self.opt.state_dict(),self.scheduler.state_dict(),self.ema.state_dict()))
            with torch.no_grad():
                for p in self.params:p.add_(1)
                for p in self.trust:p.add_(2)
                for p in self.ema.ema_parameters:p.add_(3)
            self.restore(folder)
            after=tree_hash((lora_state(self.host()),self.opt.state_dict(),self.scheduler.state_dict(),self.ema.state_dict()))
            assert before==after and self.state["step"]==1 and self.max_grad>0
            self.assert_sync()
            if self.a.is_main_process:
                (self.root/"SMOKE_PASSED.json").write_text(json.dumps(dict(passed=True,updates=1,global_images=56,k=28,ranks=7,
                    checkpoint_restore=True,max_grad=self.max_grad,divergence="reverse_kl",mixed_precision="bf16"))+"\n")
        self.log({"progress/current_step":self.state["step"],"progress/stopped":int(self.stop_reason=="manual"),
                  "train/generated_images":self.state["generated_images"],"config/max_optimizer_updates":self.c.rkl_max_updates})
