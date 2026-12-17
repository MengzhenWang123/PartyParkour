"""Index one PHP motion library as many translated layout instances."""
import torch


class FrameField:
    def __init__(self, tensor, base, offsets=None):
        self.tensor, self.base, self.offsets = tensor, base, offsets
        self.dtype, self.device = tensor.dtype, tensor.device
        self.shape = (base.time_step_total, *tensor.shape[1:])

    def __getitem__(self, key):
        frame, *rest = key if isinstance(key, tuple) else (key,)
        if isinstance(frame,slice):
            frame=torch.arange(*frame.indices(self.shape[0]),device=self.device)
        frame = torch.as_tensor(frame,device=self.device)
        slot = torch.searchsorted(self.base.motion_end_idx,frame.contiguous(),right=True)
        index = self.base.base_start[slot] + frame - self.base.motion_start_idx[slot]
        data = self.tensor[(index,*rest)]
        if self.offsets is not None:
            offset = self.offsets[slot]
            while offset.ndim < data.ndim:
                offset = offset.unsqueeze(-2)
            data = data + offset
        return data

    def nonzero(self):
        if self.tensor is not self.base.loader.motion_ends:
            raise TypeError("Only motion boundaries support nonzero")
        return (self.base.motion_end_idx-1).unsqueeze(-1)


class LayoutMotions:
    def __init__(self, loader, rows):
        self.loader=loader
        dev=loader._joint_pos.device
        ends=loader.motion_ends.nonzero().flatten()+1
        starts=torch.cat((ends.new_zeros(1),ends[:-1]))
        clip=torch.tensor([row["clip"] for row in rows],device=dev)
        self.base_start=starts[clip]
        self.motion_end_idx=(ends[clip]-self.base_start).cumsum(0)
        self.motion_start_idx=torch.cat((ends.new_zeros(1),self.motion_end_idx[:-1]))
        self.num_motions=len(rows)
        self.time_step_total=int(self.motion_end_idx[-1])
        self.origins=torch.tensor([r["origin"] for r in rows],device=dev)
        for name in ("_joint_pos","_joint_vel","_body_pos_w","_body_quat_w",
                     "_body_lin_vel_w","_body_ang_vel_w","motion_ends","motion_idxs"):
            data=getattr(loader,name)
            setattr(self,name,FrameField(data,self,self.origins if name=="_body_pos_w" else None))

    def __getattr__(self,name):
        return getattr(self.loader,name)

    def get_joint_pos(self,frames):
        return self._joint_pos[frames][:,self.loader._joint_indexes]

    def get_joint_vel(self,frames):
        return self._joint_vel[frames][:,self.loader._joint_indexes]

