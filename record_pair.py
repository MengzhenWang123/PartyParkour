"""Replay the same clean Isaac policy on paired, held-out layouts before reset."""
import json
import os
import traceback

import numpy as np
import torch

from evaluate import evaluate
from isaac_env import ROOT, build
from shared_motion import LayoutMotions
from holosoma.utils.sim_utils import close_simulation_app

OUT = ROOT / 'replay_10k'
DATA = ROOT / 'layouts_no94'
TRAIN = ROOT / 'training'
SPLITS = ('validation', 'confirmation')


class Recorder:
    def __init__(self, env, cmd, cfg, rows):
        self.env, self.cmd = env, cmd
        self.origin = torch.tensor([r['origin'] for r in rows], device=env.device) + env.simulator.scene.env_origins
        self.frames = []
        spec = cfg.termination.terms['bad_tracking'].params
        limbs = list(spec['bad_motion_body_pos_body_names'])
        self.keys = ['torso_position', 'gravity_z'] + limbs
        self.limbs = [list(cmd.motion_cfg.body_names_to_track).index(n) for n in limbs]
        self.limits = [spec['bad_ref_pos_threshold'], spec['bad_ref_ori_threshold']] + [spec['bad_motion_body_pos_threshold']]*len(limbs)

    def add(self, active):
        from holosoma.managers.observation.terms.wbt import gravity_vector
        from holosoma.utils.rotations import quat_rotate_inverse
        c, env = self.cmd, self.env
        rt = env.simulator.robot_root_states
        actual = torch.cat((rt[:, :3]-self.origin, rt[:, [6,3,4,5]], env.simulator.dof_pos), -1)
        ref = torch.cat((c.root_pos_w-self.origin, c.root_quat_w[:, [3,0,1,2]], c.joint_pos), -1)
        g = gravity_vector(env)
        z = quat_rotate_inverse(c.robot_ref_quat_w, g, w_last=True)[:, 2]
        goal = quat_rotate_inverse(c.ref_quat_w, g, w_last=True)[:, 2]
        errors = torch.cat(((c.robot_ref_pos_w-c.ref_pos_w).norm(dim=-1, keepdim=True),
                            (z-goal).abs()[:, None],
                            (c.robot_body_pos_w[:, self.limbs]-c.body_pos_relative_w[:, self.limbs]).norm(dim=-1)), 1)
        self.frames.append((actual, ref, errors, active.clone()))


@torch.inference_mode()
def main():
    archived = [json.loads((TRAIN/f'10000_{s}_clean.json').read_text()) for s in SPLITS]
    policy = TRAIN / 'teacher_010000.ts'
    ids = [i for i in range(216, 296) if archived[0]['cases'][i]['outcome'] == 1 and archived[1]['cases'][i]['outcome'] == 0]
    env, cmd, app, cfg, manifest, _ = build(2*len(ids), 'validation', DATA, seed=37, clean=True)
    try:
        from policy_bridge import load_bridge
        source = {(r['split'],r['clip']): r for r in manifest['layouts'] if r['split'] in SPLITS}
        rows = [source[s,i] for s in SPLITS for i in ids]
        for case,s in zip(archived, SPLITS):
            assert case['policy']==str(policy) and case['mesh']==manifest['sha256'] and case['split']==s and not case['perturbed']
            assert all(case['cases'][i]['slot']==source[s,i]['slot'] for i in ids)
        # Only the replay uses a paired batch. Keep the original full mesh, reference indices and translations.
        cmd.motion = LayoutMotions(cmd.motion.loader, rows)
        model = load_bridge(env, policy, False)
        recorder = Recorder(env,cmd,cfg,rows)
        act = model.act
        def with_initial_pose(*args):
            if not recorder.frames:
                recorder.add(torch.ones(len(rows),dtype=torch.bool,device=env.device))
            return act(*args)
        model.act = with_initial_pose
        cases = evaluate(env,cmd,rows,model,False,diagnostic=recorder)
        poses, refs, errors, live = (torch.stack(a).cpu().numpy() for a in zip(*recorder.frames))
        with np.load(DATA/'surfaces.npz') as surfaces:
            faces,ends = surfaces['faces'],surfaces['ends']
        records = []
        for j,(case,row) in enumerate(zip(cases,rows)):
            i,k,n = row['clip'],j//len(ids),case['steps']
            assert np.array_equal(np.flatnonzero(live[:,j]),np.arange(n+1))
            old = archived[k]['cases'][i]
            slot = row['slot']
            mesh = faces[ends[slot-1]:ends[slot]]
            filename = f'{"AB"[k]}_{i}.npz'
            np.savez_compressed(OUT/filename, state=poses[:n+1,j], reference=refs[:n+1,j], times=np.arange(n+1)*env.dt,
                                names=np.array(env.robot_config.dof_names), faces=mesh, clip=i, outcome=case['outcome'],
                                steps=n, errors=errors[:n+1,j], fields=recorder.keys, limits=recorder.limits)
            tripped = {key:[float(val),float(lim)] for key,val,lim in zip(recorder.keys,errors[n,j],recorder.limits) if val>lim}
            records.append(dict(**case, split=row['split'], seed=row['seed'], geometry=row['geometry'],
                                archived=old, matches=old==case, file=filename, thresholds_exceeded=tripped))
        path = OUT/'index.json'
        path.with_suffix('.part').write_text(json.dumps(dict(policy=str(policy), mesh=manifest['sha256'],envs=len(rows),
                   seed=37,perturbed=False,cases=records),indent=2))
        path.with_suffix('.part').replace(path)
        print('Paired clips with both original results and step counts reproduced:',
              [i for j,i in enumerate(ids) if records[j]['matches'] and records[j+len(ids)]['matches']],flush=True)
    except BaseException:
        traceback.print_exc()
        os._exit(1)
    close_simulation_app(app)


if __name__ == '__main__':
    main()
