import json,os,math,time
from pathlib import Path
import torch
import torch.distributed as dist
from link_assets import PARENT,SOURCE,TEACHER,sha,FROZEN_SHA
from link_assets import VARIANT
assert VARIANT=='E'
from link_task import LinkTask
from keep import KeepMixin,KEEP_WEIGHT
from vision_student import VisionStudent

OUT=Path(os.environ['LINK_OUT']);FIRST=26001;LAST=29000

class LinkStudent(KeepMixin,VisionStudent):
    def log_link(self,tag,**data):
        s=json.dumps(dict(tag=tag,rank=dist.get_rank(),iteration=self.current_learning_iteration,time=time.time(),**data),allow_nan=False)
        print('LINK',s,flush=True)
        with (OUT/f'rank{dist.get_rank()}.jsonl').open('a') as f:print(s,file=f)

    def load_teacher(self,paths):
        assert self.is_multi_gpu and dist.get_world_size()==2 and self.env.num_envs==4096
        self.load(str(SOURCE));assert self.current_learning_iteration==FIRST-1 and self.ppo_coef==.9
        ck=torch.load(SOURCE,map_location='cpu',weights_only=False);m=ck['link3']
        assert m['frozen_sha']==FROZEN_SHA and m['variant']=='D_triple' and m['parts']==(205,205,204) and m['teacher_control']==0
        assert ck['iter']==FIRST-1 and m['keep_coef']==KEEP_WEIGHT and m['clock']==624025
        assert m['layout_sha']=='a6b0f77068f32f760ef46e0cf02018c9223171578e0281a9719f4a9ffde43b91'
        assert abs(self.learning_rate-ck['learning_rate'])<1e-10
        before=ck['model_state_dict']
        for name,model in [('student',self.policy.student),('depth_backbone',self.policy.depth_backbone),('critic',self.policy.critic)]:
            for key,tensor in model.state_dict().items():
                assert torch.equal(tensor.cpu(),before[name+'.'+key]),(name,key)
        assert len(self.optimizer.state)==29 and {int(s['step']) for s in self.optimizer.state.values()}=={FIRST*192}
        self.probs=m['skill_probs'];assert len(self.probs)==5 and min(self.probs)>0 and abs(sum(self.probs)-1)<1e-6
        super().load_teacher([str(TEACHER)])
        cmd=self.unified_teacher.cmd.command
        for k in ('gate_bin_sum','gate_bin_cnt'):getattr(cmd,'_'+k).copy_(m[k])
        cmd._gate_seen=m['gate_seen']
        self.current_learning_iteration=FIRST;self.env.common_step_counter=m['clock']-1
        self.env.curriculum_manager.get_term('relax_termination').step()
        self.link=LinkTask(self.env,cmd,OUT);self.link.install(self.probs)
        assert self.link.parts==((205,205,204) if VARIANT=='D' else (205,205,102,102)) and self.link.n==614
        self.freeze_base()
        self.saved=-1;self.started=time.time();self.first_reward=0
        self.log_link('READY',variant=VARIANT,transition='high_quad_third_once_v1',keep_coef=KEEP_WEIGHT,single_probs=self.probs,pair_rows=self.link.n,lr=self.learning_rate,parent=PARENT,gate_seen=cmd._gate_seen,frozen=FROZEN_SHA,parts=self.link.parts,clock=self.env.common_step_counter,groups=torch.bincount(self.link.group).tolist())

    def learn(self,num_learning_iterations=None):
        super().learn(LAST-FIRST+1);dist.barrier()
        assert self.current_learning_iteration==LAST and (OUT/f'model_{LAST}.pt').is_file()
        self.log_link('DONE')

    def adjust_ppo_dagger_coeff(self,iteration):self.ppo_coef=.9

    def _get_ppo_gate(self):
        gate=super()._get_ppo_gate().clone();gate[:self.link.n]=1.;return gate

    def _training_step(self):
        i=self.current_learning_iteration;n=self.link.n;buf=self.storage
        if i==FIRST or i%25==0:
            assert not self.link.fault.item() and not self.bad_label.item()
            assert not buf['teacher_actions'][:,:n].count_nonzero().item()
            assert buf['teacher_actions'][:,n:].count_nonzero().item()>0
            assert (buf['ppo_gate'][:,:n]==1).all().item() and torch.isfinite(buf['returns']).all().item()
            commands=buf['actor_obs'][:,:n,-15:]
            assert (commands.sum(-1)==1).all().item() and buf['depth_obs'][:,:n].float().std().item()>0
            self.first_reward=buf['rewards'][:,:n].mean().item()
        self.cache_reference(n,i==FIRST)
        result=super()._training_step()
        assert all(math.isfinite(x) for x in result.values())
        if i==FIRST:
            w=torch.cat([p.detach().flatten() for p in self.policy.student.parameters()]);w0=w.clone()
            dist.broadcast(w0,src=0);delta=(w-w0).abs().max();dist.all_reduce(delta,op=dist.ReduceOp.MAX)
            assert delta.item()<1e-5 and {int(s['step']) for s in self.optimizer.state.values()}=={(i+1)*192}
            self.log_link('SYNC',delta=delta.item(),pair_mean=self.first_reward,loss=result)
            if self.is_main_process:self.save()
            dist.barrier();assert (OUT/f'model_{FIRST}.pt').is_file()
        if i in (FIRST,FIRST+1,FIRST+4) or i%25==0 or (i<=FIRST+60 and i%5==0):
            self.log_link('UPDATE',elapsed=time.time()-self.started,tsi=self.link.tsi.stats(),counts=self.link.sums.long().tolist(),recovery=self.link.recovery_stats.tolist(),loss=result,pair_mean=self.first_reward,free_mib=torch.cuda.mem_get_info()[0]//2**20)
        return result

    def _checkpoint_metadata(self,iteration=None):
        data=super()._checkpoint_metadata(iteration=iteration);cmd=self.unified_teacher.cmd.command
        data['link4']=dict(parent_sha=PARENT,tsi='high_quad_third_once_v1',frozen_sha=FROZEN_SHA,parts=self.link.parts,skill_probs=self.probs,clock=self.env.common_step_counter,
            gate_seen=cmd._gate_seen,gate_bin_sum=cmd._gate_bin_sum,gate_bin_cnt=cmd._gate_bin_cnt,
            layout_sha=sha(OUT/'lanes.npy'),pair_rows=self.link.n,teacher_control=0,keep_coef=KEEP_WEIGHT,variant=VARIANT)
        return data

    def save(self,path=None,name='last.ckpt'):
        i=self.current_learning_iteration
        if i==self.saved:return
        tmp=Path(self.log_dir)/f'model_{i}.partial';dest=OUT/f'model_{i}.pt'
        assert self.is_main_process and (i==FIRST or i%500==0) and not tmp.exists() and not dest.exists()
        super().save(str(tmp))
        ck=torch.load(tmp,map_location='cpu',weights_only=False)
        assert ck['iter']==i and ck['link4']['parent_sha']==PARENT and {int(s['step']) for s in ck['optimizer_state_dict']['state'].values()}=={(i+1)*192}
        os.link(tmp,dest);tmp.unlink();self.saved=i
        self.log_link('SAVED',sha=sha(dest))
