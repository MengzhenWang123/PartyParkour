"""Export the pinned PHP scenarios with their paired motion and terrain files."""
import json
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import random

import numpy as np
from motion_matching import run

ROOT = Path(__file__).resolve().parent
SPECS = json.loads((ROOT / "additional_skill_scenarios.json").read_text())["scenarios"]


def generate(item):
    group, index, config = item
    output = ROOT / "motions" / group["scenario"]
    output.mkdir(parents=True, exist_ok=True)
    name = config["name"]
    files = [output / (name + suffix) for suffix in ("_motion.npz", "_terrain.npy", "_terrain.obj")]
    if not all(path.is_file() and path.stat().st_size for path in files):
        random.seed(index + 370001)
        np.random.seed(index + 370001)
        run.process_scenario(config, str(output), True, group["speedup"])
    with np.load(files[0], allow_pickle=False) as data:
        frames = len(data["joint_pos"])
        for key in ("body_pos_w", "body_quat_w", "joint_vel", "vel_cmd"):
            assert data[key].shape[0] == frames and np.isfinite(data[key]).all(), (name, key)
        assert np.isfinite(data["joint_pos"]).all() and int(data["fps"].item()) == 50
        assert data["joint_pos"].shape == (frames, 29)
        assert data["body_pos_w"].shape == (frames, 30, 3)
    boxes = np.load(files[1], allow_pickle=False)
    assert boxes.ndim == 3 and boxes.shape[0] > 0 and boxes.shape[1:] == (64, 10)
    assert np.isfinite(boxes).all()
    return {"group": group["scenario"], "name": name, "frames": frames, "boxes": boxes.shape[0]}


if __name__ == "__main__":
    run.num_terrain_variants = 64
    configs = [cfg for g in SPECS for cfg in g["configs"]]
    for g in SPECS:
        assert len(g["configs"]) == len({c["name"] for c in g["configs"]})
    run.init_worker(run.collect_required_skills(configs))
    # Unix fork shares the already-built read-only reference databases.
    jobs = [(g, i, cfg) for g in SPECS for i, cfg in enumerate(g["configs"])]
    jobs.sort(key=lambda item: item[1])
    with ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context("fork")) as pool:
        results = list(pool.map(generate, jobs))
    dest = ROOT / "generated.json"
    temp = dest.with_suffix(".partial")
    temp.write_text(json.dumps(results, indent=2))
    temp.replace(dest)
