import json,os
from pathlib import Path
import torch
from isaac_env import build,physical_scan,contacts,ROOT
from rented_student import initial_observation
from holosoma.utils.sim_utils import close_simulation_app

def main():
    directory=ROOT/os.environ.get("PHP_LAYOUT_DIR","fixture_layouts")
    env,cmd,app,cfg,manifest,rows=build(14,"train",directory)
    try:
        n=env.num_envs
        env.set_is_evaluating()
        m=len(manifest["clips"])
        picks=torch.tensor([i%m+(i%64)*m for i in range(n)],device=env.device)
        initial_observation(env,cmd,picks)
        env.is_evaluating=False
        assert torch.equal(cmd.motion_ids,picks)
        assert list(env.robot_config.dof_names)==[env.simulator._robot.joint_names[i] for i in env.simulator.dof_ids]
        default=env.default_dof_pos-env.default_dof_pos_base
        assert default.abs().max()<=.03001
        statistics=dict(contact_count=0,terminations=0,min_reward=1e9,max_reward=-1e9)
        for _ in range(100):
            scan=physical_scan(env)
            assert scan.shape==(n,289) and scan.isfinite().all()
            flags,names=contacts(env,cfg)
            assert not any("wrist_yaw" in k or "ankle_roll" in k or "foot_contact_point" in k for k in names)
            target=cmd.joint_pos-env.default_dof_pos
            _,reward,done,_=env.step({"actions":target})
            assert reward.isfinite().all()
            statistics["contact_count"]+=int(flags.sum())
            statistics["terminations"]+=int(done.sum())
            statistics["max_reward"]=max(statistics["max_reward"],float(reward.max()))
            statistics["min_reward"]=min(statistics["min_reward"],float(reward.min()))
        result=dict(statistics,envs=n,physics_control_steps=100,groups=manifest["groups"],layout_count=len(rows),
                    actions="reference joint position feedback",observed_body_names=names,
                    anchor=cmd.motion_cfg.body_name_ref,scan=[17,17],physics_dt=float(env.dt),
                    reward={k:v.weight for k,v in cfg.reward.terms.items()},strict_bad_tracking=cfg.termination.terms["bad_tracking"].params)
        (directory/"physics_check.json").write_text(json.dumps(result,default=str,indent=2))
        print("REAL_ISAAC_CHECK_OK",statistics,flush=True)
    except BaseException:
        import traceback
        traceback.print_exc()
        raise
    finally:
        close_simulation_app(app)
if __name__=="__main__": main()

