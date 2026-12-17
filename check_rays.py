import os,json
from pathlib import Path
import torch,php_height
from raster_query import ray
php_height.setup()
torch.manual_seed(73)
root=Path(os.environ["PHP_LAYOUT_DIR"])
table=php_height.tables[0][0]
# Pick points within each local sparse grid, including the interiors and edges of obstacles.
B=2048
s=torch.randint(len(table),(B,),device="cuda")
grids=table[s]
xy=(grids[:,:2,None]+torch.rand(B,2,64,device="cuda")*grids[:,2:4,None])/4
x,y=[p.contiguous().requires_grad_() for p in xy.unbind(1)]
ids=torch.zeros(B,1,7,device="cuda")
ids[:,0,0]=s
ids[:,0,1]=1
z=php_height.top(ids,x,y)
old=php_height.top_reference(ids,x,y)
diff=(z-old).abs().max().item()
assert diff<.002,diff
g=torch.autograd.grad(z.sum(),(x,y))
expected=torch.autograd.grad(old.sum(),(x,y))
assert all(torch.allclose(a,b,atol=.0002,rtol=.001) for a,b in zip(g,expected))
record=dict(points=x.numel(),hits=int((z>.01).sum()),maximum_height_difference_m=diff,gradients_match=True)
(root/"ray_check.json").write_text(json.dumps(record))
print(record)

