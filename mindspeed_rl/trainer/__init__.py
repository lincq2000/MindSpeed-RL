# Copyright (c) 2024, HUAWEI CORPORATION.  All rights reserved.
__all__ = ['RayGRPOTrainer', 'RayDAPOTrainer', 'RayPPOTrainer', 'RayKDTrainer']

from .grpo_trainer_hybrid import RayGRPOTrainer
from .dapo_trainer_hybrid import RayDAPOTrainer
from .ppo_trainer_hybrid import RayPPOTrainer
from .kd_trainer_hybrid import RayKDTrainer
