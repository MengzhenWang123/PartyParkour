"""PHP distillation adapter for the exported pelvis-anchored teacher."""
from dataclasses import replace
import torch
from wbt_training.utils.student_teacher import PhpDistillationPPO
from policy_bridge import load_bridge

class UnifiedTeacherDistillation(PhpDistillationPPO):
    def load_teacher(self, paths):
        paths=[paths] if isinstance(paths,str) else list(paths)
        if len(paths)!=1: raise ValueError("One unified policy is required")
        self.unified_teacher=load_bridge(self.env,paths[0])
        column=self.policy.routing_column

        def labels(teacher_obs,teacher_idx=None):
            actions=self.unified_teacher.act(teacher_obs)
            return torch.where(teacher_obs[:,column,None]>=0,actions,0.)
        self.policy.teacher_act=labels
        self.policy.set_loaded_teachers([True])

def configure_student(config,checkpoint):
    return replace(config,
                   training=replace(config.training,teacher_checkpoint=str(checkpoint)),
                   algo=replace(config.algo,_target_="student_query.UnifiedTeacherDistillation"))

