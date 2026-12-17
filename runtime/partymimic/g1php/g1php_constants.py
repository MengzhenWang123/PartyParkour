"""Keep the PHP collision asset and use PartyMimic's position actuators."""
from dataclasses import replace
import os
from pathlib import Path

import mujoco

from partymimic.g1.g1_constants import SPEC as G1_SPEC, get_robot_cfg as base_cfg
from partymimic.motion import load_npz


ROBOT_XML = Path(os.environ["PHP_PARTYMIMIC_ROBOT_XML"]).resolve(strict=True)


def robot_spec():
    return mujoco.MjSpec.from_file(str(ROBOT_XML))


def robot_config():
    return replace(base_cfg(), spec_fn=robot_spec)


SPEC = replace(G1_SPEC, name="g1php", mjcf_path=str(ROBOT_XML), robot_cfg=robot_config,
               motion_glob="*.npz", load_motion=load_npz, nconmax=320, njmax=600)
