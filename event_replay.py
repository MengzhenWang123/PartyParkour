import torch
from partymimic.buffer import ReplayBuffer as BaseReplayBuffer

class ReplayBuffer(BaseReplayBuffer):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.fields["events"]=(27,torch.bool)
        self.data["events"]=torch.zeros(self.T,self.N,27,dtype=torch.bool,device=self.device)

    def event_batch(self,count):
        age=self._randint(self.size_t,count)
        env=torch.randint(self.N,(count,),device=self.device)
        row=self._row(age)
        return {k:self.data[k][row,env] for k in ("s1","a","xi","events")}

