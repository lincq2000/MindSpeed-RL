# Copyright (c) 2025, HUAWEI CORPORATION.  All rights reserved.
"""
Knowledge Distillation (KD) Trainer.

This module implements the trainer for topk logits knowledge distillation,
where a student model learns to mimic a teacher model's output distribution.
Unlike GRPO/PPO, KD training does not require reward computation or advantage
estimation - it directly minimizes the KL divergence between student and teacher.
"""
import time
from typing import List, Union

import ray
import torch
from codetiming import Timer

from mindspeed_rl.trainer.utils.transfer_dock import put_prompts_experience, GRPOTransferDock
from mindspeed_rl.utils.tokenizer import BaseTokenizer
from mindspeed_rl.trainer.base import RayBaseTrainer
from mindspeed_rl.trainer.utils import MMGRPOTransferDock
from mindspeed_rl.workers.scheduler.launcher import RayActorGroup
from mindspeed_rl.utils.loggers import Loggers
from mindspeed_rl.utils.metrics import Metric
from mindspeed_rl.utils.utils import metrics_post_processing, metrics_sort, is_multimodal


class RayKDTrainer(RayBaseTrainer):
    """
    RayKDTrainer class for Knowledge Distillation training.
    
    This trainer runs on the driver process and coordinates the KD training loop:
    1. Load prompts and labels from dataset
    2. Compute teacher model's topk logits (reference worker)
    3. Update student model to minimize KL divergence with teacher
    
    Unlike GRPO/PPO trainers, KD trainer:
    - Does NOT generate sequences (uses pre-existing labels)
    - Does NOT compute rewards or advantages
    - Does NOT require old_log_prob computation
    
    Args:
        actor_worker: RayActorGroup The student model worker group.
        ref_worker: RayActorGroup The teacher model worker group.
        train_iters: int The number of training iterations.
        save_interval: int The interval for saving checkpoints.
        kl_ctrl_type: str The type of KL divergence control.
        init_kl_coef: float The initial coefficient for KL penalty.
        global_batch_size: int The global batch size for training.
        micro_batch_size: int The micro batch size for training.
        n_samples_per_prompt: int The number of samples per prompt.
        tokenizer: BaseTokenizer The tokenizer to use.
        dataset_additional_keys: List[str] Additional keys in the dataset.
        blocking: bool Whether to enable blocking mode.
        guarantee_order: bool Whether to guarantee data order.
        topk: int Number of top logits to use for distillation.
        vocab_size: int Vocabulary size of the model.
        **kwargs: Additional parameters.
    """

    def __init__(
            self,
            actor_worker: RayActorGroup,
            ref_worker: RayActorGroup,
            train_iters: int = 1,
            save_interval: int = 1,
            kl_ctrl_type: str = 'fixed',
            init_kl_coef: float = 0.01,
            global_batch_size: int = 1,
            micro_batch_size: int = 1,
            n_samples_per_prompt: int = 1,
            tokenizer: BaseTokenizer = None,
            dataset_additional_keys: List[str] = None,
            blocking: bool = False,
            guarantee_order: bool = False,
            num_cpus_for_local_task: int = 1,
            topk: int = 10240,
            vocab_size: int = 151936,
            **kwargs
    ):
        # KD doesn't need reward workers, pass empty list
        super().__init__(
            actor_worker,
            ref_worker,
            reward_list=[],  # No reward for KD
            train_iters=train_iters,
            save_interval=save_interval,
            kl_ctrl_type=kl_ctrl_type,
            kl_horizon=1000,
            kl_target=100.0,
            adv_estimator="group_norm",
            init_kl_coef=init_kl_coef,
            global_batch_size=global_batch_size,
            micro_batch_size=micro_batch_size,
            n_samples_per_prompt=n_samples_per_prompt,
            tokenizer=tokenizer,
            dataset_additional_keys=dataset_additional_keys,
            blocking=blocking,
            guarantee_order=guarantee_order,
            num_cpus_for_local_task=num_cpus_for_local_task,
            **kwargs
        )

        self.transfer_dock = None
        self.mm_transfer_dock = None
        self.metrics = Metric()
        self.topk = topk
        self.vocab_size = vocab_size
        self.transfer_dock_init()
        self.kwargs = kwargs

    def transfer_dock_init(self):
        """Initialize transfer dock for data exchange between workers."""
        # Use GRPO transfer dock with KD-specific columns
        kd_columns = ['ref_topk_idx']
        if self.dataset_additional_keys:
            addition_columns = list(self.dataset_additional_keys) + kd_columns
        else:
            addition_columns = kd_columns
        
        self.transfer_dock = GRPOTransferDock.remote(
            prompts_num=self.global_batch_size,
            n_samples_per_prompt=self.n_samples_per_prompt,
            metrics=self.metrics,
            addition_columns=addition_columns
        )
        
        if is_multimodal():
            self.mm_transfer_dock = MMGRPOTransferDock.remote(
                self.global_batch_size, 
                self.n_samples_per_prompt,
                reuse_image_embeds=False
            )

        self.actor_worker.sync_init_transfer_dock(self.transfer_dock, self.mm_transfer_dock)
        self.ref_worker.sync_init_transfer_dock(self.transfer_dock, self.mm_transfer_dock)

    def fit(self, data_iters):
        """
        The main training loop for Knowledge Distillation.
        
        Training flow:
        1. Get batch of prompts and labels
        2. Teacher model computes topk logits
        3. Student model updates to minimize KL divergence
        """
        logger = Loggers('kd_trainer_hybrid')
        metrics = Metric()

        iteration = self.actor_worker.get_iteration()

        if self.blocking:
            logger.info(f'sync start KD training at iteration: {iteration}/{self.train_iters} ...')
        else:
            logger.info(f'async start KD training at iteration: {iteration}/{self.train_iters} ...')

        while iteration < self.train_iters:
            # Clear transfer dock for new iteration
            ray.get(self.transfer_dock.clear.remote())
            
            # Get batch from data iterator
            batch = next(data_iters)
            
            # Put prompts and labels into transfer dock
            batch_dict, indexes = put_prompts_experience(
                batch, 
                self.n_samples_per_prompt, 
                self.dataset_additional_keys
            )
            ray.get(self.transfer_dock.put_experience.remote(
                data_dict=batch_dict, 
                indexes=indexes,
                is_prompt=True
            ))

            if is_multimodal():
                ray.get(self.mm_transfer_dock.clear.remote())
                ray.get(self.mm_transfer_dock.put_experience.remote(
                    batch, 
                    indexes=[i for i in range(len(batch['prompts']) * self.n_samples_per_prompt)]
                ))

            with Timer(name='iteration', logger=None) as all_timer:
                # Step 1: Teacher model computes topk logits
                self.ref_worker.compute_ref_log_prob(blocking=self.blocking)
                self.ref_worker.wait_all_ref_objs_run_over()

                # Step 2: Student model updates with KD loss
                # Pass topk and vocab_size info for loss computation
                self.actor_worker.update(
                    self.kl_ctrl, 
                    skip_actor_log_prob=True,  # KD doesn't need old_log_prob
                    loss_meta_info={
                        'topk': self.topk,
                        'vocab_size': self.vocab_size,
                        'kl_ctrl': self.kl_ctrl
                    }
                )

                # Collect metrics
                metrics_result = ray.get(self.transfer_dock.get_metrics.remote())

            # Post-process and log metrics
            metrics_result = metrics_post_processing(metrics_result)
            metrics_result = metrics_sort(metrics_result, all_timer.last)
            metrics.update(value=metrics_result)
            
            iteration += 1
            logger.info(metrics.metric, iteration, self.train_iters)
            
            # TensorBoard logging
            if self.tensorboard is not None:
                for k, v in metrics.metric.items():
                    self.tensorboard.add_scalar(f"train/{k}", v, iteration)
            
            # WandB logging
            if self.wandb is not None:
                self.wandb.log_metrics(metrics.metric, iteration)
            
            # Save checkpoint
            if iteration % self.save_interval == 0 or iteration == self.train_iters:
                self.save_checkpoint(iteration)

        logger.info('KD training completed')
        ray.shutdown()

    def save_checkpoint(self, iteration: int):
        """Save model checkpoint."""
        self.actor_worker.save_checkpoint(iteration)
