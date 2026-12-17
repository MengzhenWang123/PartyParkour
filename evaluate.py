"""Strict first-episode completion on every motion of an explicit held-out layout split."""
import argparse,json,os,sys,traceback
from statistics import median
import torch
from isaac_env import ROOT,build
from rented_student import initial_observation
from holosoma.utils.sim_utils import close_simulation_app
from party_bridge import PartyTeacher,load_teacher

def summarize_cases(cases, control_dt):
    return dict(completed=sum(c["outcome"]==1 for c in cases),total=len(cases),
                hard_terminations=sum(c["outcome"]==0 for c in cases),
                timeouts=sum(c["outcome"]==2 for c in cases),
                median_follow_seconds=median(c["steps"] for c in cases)*control_dt)

@torch.inference_mode()
def evaluate(env,cmd,rows,model,perturbed,diagnostic=None):
    cases=[]
    ids=torch.arange(len(rows),device=env.device)
    for batch in ids.split(env.num_envs):
        slots=torch.cat((batch,batch[-1].expand(env.num_envs-len(batch))))
        real_case=torch.arange(env.num_envs,device=env.device)<len(batch)
        env.set_is_evaluating()
        initial_observation(env,cmd,slots)
        env.is_evaluating=not perturbed
        model.previous_frame.fill_(-2)
        status=torch.full_like(slots,-1)
        steps=torch.zeros_like(slots)
        check,advance=env._check_termination,cmd.step
        def check_end():
            check()
            if diagnostic is not None:
                diagnostic.add((status<0)&real_case)
            steps.add_(status<0)
            status[(status<0)&env.termination_manager.terminated.bool()]=0
            status[(status<0)&env.termination_manager.time_outs.bool()]=2
        def check_motion():
            advance()
            status[(status<0)&cmd.motion_end_reset.bool()]=1
        env._check_termination,cmd.step=check_end,check_motion
        try:
            for _ in range(int((cmd.motion.motion_end_idx[slots]-cmd.motion.motion_start_idx[slots]).max())+5):
                a=model.act(torch.ones((env.num_envs,1),device=env.device))
                if not a.isfinite().all(): raise ValueError("nonfinite action")
                env.step({"actions":a})
                if (status>=0).all(): break
            if (status<0).any(): raise RuntimeError("Unresolved episode")
        finally:
            env._check_termination,cmd.step=check,advance
        cases.extend(dict(slot=rows[i]["slot"],clip=rows[i]["clip"],outcome=int(s),steps=int(t))
                     for i,s,t in zip(batch.tolist(),status.tolist(),steps.tolist()))
    return cases

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("policy")
    p.add_argument("directory")
    p.add_argument("output")
    p.add_argument("--split",choices=["validation","confirmation","test"],default="validation")
    p.add_argument("--envs",type=int,default=64)
    p.add_argument("--perturbed",action="store_true")
    p.add_argument("--legacy",action="store_true")
    a=p.parse_args()
    sys.argv=sys.argv[:1]
    env,cmd,app,cfg,manifest,rows=build(a.envs,a.split,ROOT/a.directory,clean=not a.perturbed)
    try:
        if a.legacy:
            actor,names=load_teacher(a.policy,env.device)
            model=PartyTeacher(env,actor,names,0)
        else:
            from policy_bridge import load_bridge
            model=load_bridge(env,a.policy,a.perturbed)
        head=(ROOT/a.policy).with_suffix(".events.ts")
        diagnostic=None
        if not a.legacy and head.exists():
            from contact_diagnostics import ContactDiagnostics
            diagnostic=ContactDiagnostics(env,cfg,model,head)
        cases=evaluate(env,cmd,rows,model,a.perturbed,diagnostic)
        summary={}
        for group in manifest["groups"]:
            selected=[c for c in cases if manifest["clips"][c["clip"]]["group"]==group]
            summary[group]=summarize_cases(selected,env.dt)
        result=dict(policy=a.policy,split=a.split,perturbed=a.perturbed,fixture=manifest["fixture"],
                    mesh=manifest["sha256"],summary=summary,cases=cases)
        if diagnostic is not None: result["event_predictions"]=diagnostic.result()
        temp=(ROOT/a.output).with_suffix(".partial")
        temp.write_text(json.dumps(result,indent=2))
        temp.replace(ROOT/a.output)
        print("STRICT_EVAL",summary,flush=True)
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    close_simulation_app(app)

