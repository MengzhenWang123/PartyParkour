"""Anchor the original tasks to a frozen visual policy during PPO updates."""
from copy import deepcopy
import torch
from link_assets import FROZEN,FROZEN_SHA,sha

KEEP_WEIGHT=.25

class FrozenVisual(torch.nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.depth_backbone=deepcopy(policy.depth_backbone)
        self.student=deepcopy(policy.student)
        self.eval().requires_grad_(False)

    @torch.no_grad()
    def forward(self, actor, depth):
        return self.student(torch.cat((actor, self.depth_backbone(depth)),dim=-1))


def masked_mse(mu, target, mask):
    return ((mu-target).square().mean(-1)*mask.flatten()).mean()


class KeepMixin:
    def freeze_base(self):
        assert not self.config.empirical_normalization
        self.frozen=FrozenVisual(self.policy)
        # Restore the same 16,500 anchor as B. The active policy resumes at 26,000.
        assert sha(FROZEN)==FROZEN_SHA
        source=torch.load(FROZEN,map_location='cpu',weights_only=False)
        assert source['iter']==16500
        anchor={key:v for key,v in source['model_state_dict'].items()
                if key.startswith(('student.','depth_backbone.'))}
        self.frozen.load_state_dict(anchor,strict=True)
        assert all(torch.equal(v.cpu(),anchor[k]) for k,v in self.frozen.state_dict().items())
        assert any(not torch.equal(v.cpu(),anchor['student.'+k]) for k,v in self.policy.student.state_dict().items())
        self.storage.register('keep_mean',(29,),dtype=torch.float)
        self.storage.register('keep_mask',(1,),dtype=torch.bool)
        assert not any(p.requires_grad for p in self.frozen.parameters())

    @torch.no_grad()
    def cache_reference(self,n,initial):
        # Store labels once before shuffling. Reuse them for both learning epochs.
        b=self.storage
        mask=b['keep_mask'];mask.zero_();mask[:,n:]=True
        out=b['keep_mean'];out.zero_()
        for i in range(out.shape[0]):
            out[i,n:]=self.frozen(b['actor_obs'][i,n:],b['depth_obs'][i,n:])
        if initial:
            assert torch.isfinite(out).all() and not out[:,:n].count_nonzero()
            diff=(out[:,n:]-b['action_mean'][:,n:]).abs()
            assert torch.isfinite(diff).all() and diff.mean().item()>0
            assert mask.sum().item()==out.shape[0]*(out.shape[1]-n)
            self.log_link('REFERENCE',mae=diff.mean().item(),mask_count=mask.sum().item())

    def _update_step(self,mini_batch):
        assert not self._warmup_active
        self._keep_batch=(mini_batch['keep_mean'],mini_batch['keep_mask'])
        try:
            metrics=super()._update_step(mini_batch)
            metrics['keep_mse']=self._keep_value
            metrics['total_loss']=metrics['total_loss']+KEEP_WEIGHT*self._keep_value
            return metrics
        finally:
            self._keep_batch=None

    def _optimizer_step(self,loss):
        keep=masked_mse(self.policy.action_mean,*self._keep_batch)
        self._keep_value=keep.detach()
        return super()._optimizer_step(loss+KEEP_WEIGHT*keep)
