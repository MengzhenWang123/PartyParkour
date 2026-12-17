"""State-based PHP teacher objective for differentiable PartyMimic rollouts."""
import torch
from partymimic.rotations import mm3, mv3, rot_angle_sq, yaw_mat

def objective(mdp, S, f, a, previous_action):
    p,R,v,w,q,qd=S
    bp,br,bv,bw=mdp.kin.forward(p,R,v,w,q,qd)
    # The caller supplies the reference frame active when Isaac scores this transition.
    rp,rr,rv,rw=mdp.motion.bodies(f)
    t=mdp.php_torso
    pos,ori=bp[...,t,:],br[...,t,:,:]
    target,target_r=rp[...,t,:],rr[...,t,:,:]
    align=yaw_mat(mm3(ori,target_r.transpose(-2,-1)))
    anchor=torch.cat((pos[...,:2],target[...,2:3]),dim=-1)
    relative_p=anchor.unsqueeze(-2)+mv3(align.unsqueeze(-3),rp-target.unsqueeze(-2))
    relative_r=mm3(align.unsqueeze(-3),rr)
    limb_sq=(bp-relative_p).square().sum(-1)
    errors=((pos-target).square().sum(-1),rot_angle_sq(ori,target_r),
            limb_sq[...,mdp.php_body_ids].mean(-1),rot_angle_sq(br,relative_r)[...,mdp.php_body_ids].mean(-1),
            (bv-rv).square().sum(-1)[...,mdp.php_body_ids].mean(-1),(bw-rw).square().sum(-1)[...,mdp.php_body_ids].mean(-1))
    reward=sum(weight*torch.exp(-e/(sigma*sigma)) for e,weight,sigma in zip(errors,mdp.php_weights,mdp.php_sigmas))
    reward=reward+mdp.php_rate_weight*((a-previous_action)*mdp.php_action_ratio).square().sum(-1)
    violation=((mdp.php_soft_lo-q).relu()+(q-mdp.php_soft_hi).relu()).sum(-1)
    reward=reward+mdp.php_limit_weight*violation
    # Imagined states have no PhysX contact-force measurement. The replay reward includes it.
    position_err=errors[0].clamp_min(1e-10).sqrt()
    ori_err=(ori[...,2,2]-target_r[...,2,2]).abs()
    limb_err=limb_sq[...,mdp.php_limb_ids].amax(-1).clamp_min(1e-10).sqrt()
    p_ok=torch.sigmoid((mdp.php_limits[0]-position_err)/.02)
    r_ok=torch.sigmoid((mdp.php_limits[1]-ori_err)/.04)
    b_ok=torch.sigmoid((mdp.php_limits[2]-limb_err)/.02)
    return reward*mdp.php_dt,1.-p_ok*r_ok*b_ok
