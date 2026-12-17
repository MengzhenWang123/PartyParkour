"""PartyMimic state/transition adapter for the PHP Isaac worker."""
import atexit
import json
import os
import socket
import subprocess
from multiprocessing.connection import Connection
from pathlib import Path
import numpy as np
import torch
from partymimic.mdp import unflatten_state, MAX_STEP_REWARD

here=Path(__file__).resolve().parent

class IsaacRollouts:
    def __init__(self, count, robot, motion, mdp, layout, device):
        self.N,self.motion,self.mdp,self.layout,self.device=count,motion,mdp,layout,device
        self.names=list(motion.names)
        assert self.names==[f"php_{i:04d}" for i in range(len(self.names))]
        self.a_prev=torch.zeros(count,robot.num_joints,device=device)
        self.ep_step=torch.zeros(count,dtype=torch.long,device=device)
        self.ep_ret=torch.zeros(count,device=device)
        self.push_enabled=False
        self.alloc=None
        self.bin_G=torch.zeros(motion.num_bins,device=device)
        self.bin_fail=torch.zeros_like(self.bin_G)
        self.bin_w_avg=torch.ones_like(self.bin_G)/motion.num_bins
        parent,child=socket.socketpair()
        self.pipe=Connection(parent.detach())
        fd=child.fileno()
        child_env={**os.environ,"PHP_JOINT_ORDER":json.dumps(list(robot.joint_names)),"PM_ISAAC_FD":str(fd),"PM_ISAAC_ENVS":str(count)}
        # The worker has its own Isaac/Python installation, and sees only the rollout GPU.
        if "CUDA_VISIBLE_DEVICES" in child_env:
            child_env["CUDA_VISIBLE_DEVICES"]=child_env["CUDA_VISIBLE_DEVICES"].split(",")[0]
        self.proc=subprocess.Popen(["bash",str(here/"isaac.sh"),"worker.py"],pass_fds=(fd,),env=child_env,start_new_session=False)
        child.close()
        atexit.register(self.close)
        _,snapshot,digest,info=self.receive("ready")
        manifest=json.loads((Path(os.environ["PHP_LAYOUT_DIR"])/"manifest.json").read_text())
        assert manifest["sha256"]==digest
        self.mesh_digest=digest
        assert info["anchor"]==["torso_link"]
        self.slot_clip=torch.tensor([r["clip"] for r in manifest["layouts"] if r["split"]=="train"],device=device)
        self.counts=torch.zeros(len(self.slot_clip),device=device,dtype=torch.long)
        self.default_q=mdp.default_q
        mdp.php_torso=list(robot.tracked_bodies).index(info["anchor"][0])
        mdp.php_dt=float(info["dt"])
        mdp.php_body_ids=[list(robot.tracked_bodies).index(n) for n in info["tracked"]]
        mdp.php_limb_ids=[list(robot.tracked_bodies).index(n) for n in info["limbs"]]
        mdp.php_weights=tuple(info["weights"]);mdp.php_sigmas=tuple(info["sigmas"])
        mdp.php_rate_weight=info["rate"];mdp.php_limit_weight=info["limit"]
        mdp.php_limits=tuple(info["limits"])
        mdp.php_action_ratio=torch.tensor(info["action_ratio"],device=device)
        mdp.php_soft_lo=torch.tensor(info["lo"],device=device)
        mdp.php_soft_hi=torch.tensor(info["hi"],device=device)
        assert len(info["contact_names"])==26
        mdp.php_contact_weight=info["contact"]
        self.reward_info=info
        self.unpack(snapshot)
        if os.getenv("PHP_VERIFY_NATIVE"):
            self.compare_native()
    def compare_native(self):
        from observation import OBS_FIELDS
        from paper_model import paper_scan
        from partymimic import terrain
        self.pipe.send(("native_fields",None))
        _,data=self.receive("native_fields")
        native=torch.as_tensor(data,device=self.device)
        S=unflatten_state(self.s)
        actual=self.mdp.obs_from_height(S,native[:,131:160],self.xi,self.f,self.scan)
        predicted_scan=paper_scan(S,self.xi[...,-terrain.XI_DIM:])
        fields=[(name,width) for name,width,_ in OBS_FIELDS]+[("scan",289)]
        errors=(actual-native).abs().amax(0)
        report={name:float(chunk.max()) for (name,_),chunk in zip(fields,errors.split([n for _,n in fields]))}
        report["modeled_vs_native_scan_max_m"]=float((predicted_scan-self.scan).abs().max())
        report["modeled_vs_native_scan_over_1cm"]=int(((predicted_scan-self.scan).abs()>.01).sum())
        report["environments"]=self.N
        Path(os.environ["PHP_VERIFY_NATIVE"]).write_text(json.dumps(report,indent=2))
        if max(report[name] for name,_ in fields)>.006 or report["modeled_vs_native_scan_over_1cm"]:
            raise ValueError(f"Native teacher field comparison: {report}")
    def training_state(self):
        self.pipe.send(("sampler_state",None))
        _,buffers=self.receive("sampler_state")
        return {"mesh":self.mesh_digest,"counts":self.counts.cpu(),"sampler":buffers}

    def restore_training_state(self,control,steps,checkpoint):
        saved=control.get("isaac")
        if saved is None:
            # Earlier checkpoints exported visit counts next to last.pt.
            counts=np.load(Path(checkpoint).with_name("layout_step_counts.npy"))
            saved={"mesh":self.mesh_digest,"counts":torch.as_tensor(counts),"sampler":None}
            print("Older checkpoint: reconstructed layout counts; Isaac failure sampler starts fresh.",flush=True)
        counts=saved["counts"]
        if saved["mesh"]!=self.mesh_digest or counts.shape!=self.counts.shape or int(counts.sum())!=steps:
            raise ValueError("Checkpoint and training-layout counts disagree")
        self.counts.copy_(counts)
        if saved["sampler"] is not None:
            # The learner and Isaac can use different NumPy versions.
            payload={k:v if isinstance(v,bytes) else np.asarray(v,dtype=np.float32).tobytes()
                     for k,v in saved["sampler"].items()}
            self.pipe.send(("restore_sampler",payload))
            self.receive("restored")
    def receive(self,kind):
        while not self.pipe.poll(2):
            if self.proc.poll() is not None: raise RuntimeError(f"Isaac worker exited {self.proc.returncode}")
        packet=self.pipe.recv()
        if packet[0]=="error":raise RuntimeError(packet[1])
        if packet[0]!=kind:raise RuntimeError(f"Unexpected worker reply {packet[0]}")
        return packet
    def unpack(self,snapshot):
        self.s,self.slot,phase,self.scan,default=[torch.as_tensor(a,device=self.device) for a in snapshot]
        self.f=self.motion.clip_start[self.slot_clip[self.slot]]+phase
        if not bool((self.f<=self.motion.clip_end[self.slot_clip[self.slot]]).all()): raise ValueError("Reference frame out of bounds")
        if not torch.isfinite(self.s).all() or not torch.isfinite(self.scan).all(): raise ValueError("nonfinite Isaac observation")
        self.xi=self.layout.center.expand(self.N,-1).clone()
        self.xi[:,1:30]=default-self.default_q
        block=self.xi[:,self.layout.slices["terrain"]]
        block.zero_();block[:,0]=self.slot;block[:,1]=1
    def observe(self):
        state=unflatten_state(self.s)
        o=self.mdp.obs_from_height(state,self.a_prev,self.xi,self.f,self.scan)
        return self.mdp.add_noise(o)
    def step_core(self,a):
        self.counts.scatter_add_(0,self.slot,torch.ones_like(self.slot))
        s,f,xi,prev,length=self.s,self.f,self.xi,self.a_prev,self.ep_step
        self.pipe.send(("step",a.detach().float().cpu().contiguous().numpy().tobytes()))
        _,transition,snapshot=self.receive("step")
        s1,term,done,cut,r,contact=[torch.as_tensor(x,device=self.device) for x in transition]
        term=term.bool();done=done.bool()
        if not torch.isfinite(s1).all(): raise ValueError("nonfinite pre-reset Isaac state")
        if not torch.isfinite(r).all():raise ValueError("nonfinite reward")
        out=dict(s=s,s1=s1,f=f,xi=xi,a=a.clone(),a_prev=prev,ep_step=length,term=term,done=done,cut=cut.bool(),r=r,events=torch.cat((contact,term[:,None]),-1))
        self.ep_ret=self.ep_ret+r
        dur=length+1
        out["n_done"]=done.sum()
        out["ep_len_sum"]=torch.where(done,dur,0).sum()
        out["ep_ret_norm_sum"]=torch.where(done,self.ep_ret/(dur*MAX_STEP_REWARD),0.).sum()
        self.ep_ret=torch.where(done,0.,self.ep_ret)
        self.ep_step=torch.where(done,0,dur)
        self.a_prev=torch.where(done[:,None],0.,a)
        self.unpack(snapshot)
        return out
    def close(self):
        if self.pipe.closed:return
        try:
            self.pipe.send(None)
        except (OSError,EOFError):pass
        self.pipe.close()
        try:self.proc.wait(timeout=25)
        except subprocess.TimeoutExpired:
            self.proc.terminate()
            try:self.proc.wait(timeout=12)
            except subprocess.TimeoutExpired:self.proc.kill();self.proc.wait()

@torch.no_grad()
def verify(env,pi,wm,critic,motion,K,Hh,layout,collect_step,replay_checks):
    from partymimic import terrain
    import hashlib
    import json
    def digest(net):
        h=hashlib.sha256()
        for name,t in net.state_dict().items():
            h.update(name.encode());h.update(t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
        return h.hexdigest()
    models=(pi,wm,critic)
    h0=[digest(n) for n in models]
    from objective import objective
    gaps=[]
    done_count=0;max_scan=0.;max_forecast=0.;slots=set()
    for index in range(160):
        slots.update(env.slot.tolist())
        reconstructed=terrain.scan(unflatten_state(env.s),env.xi[:,-terrain.XI_DIM:])
        max_scan=max(max_scan,float((reconstructed-env.scan).abs().max()))
        out=collect_step()["transition"]
        pred=wm.step(unflatten_state(out["s"]),out["a"],out["a_prev"],layout.normalize(out["xi"]))
        frame=out["f"]
        imagined,soft_done=objective(env.mdp,unflatten_state(out["s1"]),frame,out["a"],out["a_prev"])
        assert imagined.isfinite().all() and soft_done.isfinite().all()
        gaps.append((imagined-out["r"]).abs().mean().item())
        assert all(t.isfinite().all() for t in pred) and out['s'].shape==out['s1'].shape
        done_count+=int(out["n_done"])
        if index==30:
            assert out["done"][0] and out["cut"][0] and env.ep_step[0]==0
            assert (env.a_prev[0]==0).all()
        max_forecast=max(max_forecast,float((pred[0]-out['s1'][:,:3]).norm(dim=-1).max()))
    replay_checks()
    assert all(digest(net)==s for net,s in zip(models,h0))
    assert done_count>0 and max_scan<.015,(done_count,max_scan)
    result=dict(transitions=env.N*160,visited_slots=sorted(slots),episodes_ended=done_count,
                actor_world_model_critic_hashes_unchanged=True,optimizer_steps=0,real_reward="PHP g1_wbt_terrain_ref",imagined_reward_mean_absolute_difference=float(np.mean(gaps)),injected_timeout_for_reset_check=1,
                max_scan_difference_m=max_scan,max_one_step_base_prediction_error_m=max_forecast,
                adaptive_training_sampler=env.reward_info["adaptive"],replay_reward_and_reset_history_checked=True,
                critic_and_imagined_objective_forward_checked=True)
    p=Path(os.environ["PM_ISAAC_VERIFY_RESULT"])
    p.write_text(json.dumps(result,indent=2))
    env.close()
    print("ISAAC_READONLY_OK",result,flush=True)
