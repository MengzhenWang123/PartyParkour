"""Export the original frozen PartyMimic actor without a MuJoCo import at runtime."""
import json
from pathlib import Path
import sys

import torch

from partymimic import networks, terrain


def main():
    torch.set_num_threads(1)
    source, target = map(Path, sys.argv[1:])
    checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    args, state = checkpoint["args"], checkpoint["pi"]
    if args.get("php_teacher_schema")!="php-torso-native-v2":
        raise ValueError("Checkpoint has a different teacher interface")
    assert args["interface"] == "joint" and args["obs_err"] == "none"
    assert args["ref_enc"] == "mlp" and not args["grip"]
    assert args["hist"] == args["goal_frames"] == 10
    from partymimic.g1.g1_constants import G1_JOINT_NAMES
    assert args["robot"] == "g1php"
    names = list(G1_JOINT_NAMES)
    if list(checkpoint.get("dof_names", names)) != names or len(set(names)) != 29:
        raise ValueError("Unexpected teacher joint order")
    scan = bool(args.get("actor_scan", False))
    if scan and (not args["terrain"] or args.get("terrain_soft", 0) != 0):
        raise ValueError("Isaac export requires hard terrain heights")
    from paper_model import OBS_FIELDS,configure_terrain
    configure_terrain()
    obs_dim = sum(n for _,n,_ in OBS_FIELDS) + terrain.SCAN_DIM
    assert scan and torch.all(state["ref_alpha"]==1)
    networks.AMP_DTYPE = None
    actor = networks.Policy(
        obs_dim, 730, 29, hist=10,
        enc_hidden=tuple(map(int, args["enc_hidden"].split(","))),
        dec_hidden=tuple(map(int, args["dec_hidden"].split(","))),
        ref_skip=(15, state["ref_q0"].tolist(), state["ref_alpha"].tolist()),
        **({"actor_scan": True} if scan else {}),
    )
    actor.load_state_dict(state, strict=True)
    if scan:
        actor.register_buffer("scan_points_xy", terrain.scan_points("cpu"))
    actor.requires_grad_(False).eval()
    x = torch.zeros(2, 10, obs_dim)
    g = torch.zeros(2, 730)
    traced = torch.jit.trace(actor, (x, g))
    torch.manual_seed(0)
    x, g = torch.randn(5, 10, obs_dim), torch.randn(5, 730)
    action = traced(x, g)
    assert action.shape == (5, 29) and torch.isfinite(action).all()
    torch.testing.assert_close(action, actor(x, g))
    torch.jit.save(traced, str(target), _extra_files={
        "teacher.json": json.dumps({"iteration": checkpoint["iteration"], "dof_names": names,
                                    "obs_dim": obs_dim, "scan": "pelvis_z_minus_top_minus_0.5","schema":"php-torso-native-v2","fields":OBS_FIELDS}),
    })
    if "wm" in checkpoint:
        from paper_model import ContactTermination
        head=ContactTermination(26).net.eval()
        head.load_state_dict({k.removeprefix("events.net."):v for k,v in checkpoint["wm"].items() if k.startswith("events.net.")})
        torch.jit.script(head).save(str(target.with_suffix(".events.ts")))
    print(f"Exported teacher at iteration {checkpoint['iteration']} with {obs_dim} observation values", target, flush=True)


if __name__ == "__main__":
    main()
