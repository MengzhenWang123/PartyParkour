from pathlib import Path
import json,os
import numpy as np
import torch
import physical_height as ph
root=Path(os.environ["PHP_LAYOUT_DIR"])
ph.setup()
with np.load(root/"isaac_ray_oracle.npz") as db:
    xy=torch.from_numpy(db["global_xy"]).cuda()
    truth=torch.from_numpy(db["z"]).cuda()
x,y=(t.contiguous().requires_grad_() for t in xy.unbind(-1))
h=ph.sample(x,y)[0]
dx,dy=torch.autograd.grad(h.sum(),(x,y))
err=(h-truth).abs()
summary=dict(rays=len(h),above_one_cm=int((err>.01).sum()),max_error_m=float(err.max()),p99_error_m=float(err.quantile(.99)),
             finite_gradients=bool(dx.isfinite().all() and dy.isfinite().all()))
print(summary,flush=True)
(root/"physical_rays.json").write_text(json.dumps(summary))
assert summary["above_one_cm"]==0 and summary["finite_gradients"],summary

