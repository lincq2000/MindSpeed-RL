# Copyright (c) 2025, HUAWEI CORPORATION.  All rights reserved.
"""
Knowledge Distillation Reference Worker.

This module implements a reference worker that outputs topk logits and indices
for knowledge distillation training. The teacher model computes full logits
but only transfers topk values to reduce memory and communication overhead.
"""

import copy
import time
from typing import Callable
import logging as logger

import ray
import torch
from torch.nn.utils.rnn import pad_sequence

from mindspeed_rl.config_cls.megatron_config import MegatronConfig
from mindspeed_rl.config_cls.rl_config import RLConfig
from mindspeed_rl.config_cls.generate_config import GenerateConfig
from mindspeed_rl.models.reference import Reference
from mindspeed_rl.utils.pad_process import truncate_rows, remove_padding_and_split_to_list
from mindspeed_rl.utils.tokenizer import BaseTokenizer
from mindspeed_rl.workers.base_worker import BaseWorker
from mindspeed_rl.utils.compute import get_parallel_state
from mindspeed_rl.trainer.utils.parallel_state import (
    is_pipeline_last_stage, 
    get_tensor_model_parallel_rank, 
    get_context_parallel_rank
)
from mindspeed_rl.utils.loggers import Loggers
from mindspeed_rl.utils.utils import mstx_timer_decorator, is_multimodal

logger = Loggers(__name__)


class KDReferenceWorkerBase(BaseWorker):
    """
    Knowledge Distillation Reference Worker.
    
    This worker computes teacher model logits and extracts topk values and indices
    for efficient knowledge distillation. Instead of transferring full vocabulary
    logits, only topk logits are transferred to reduce memory usage.
    
    Args:
        megatron_config: MegatronConfig Configuration for Megatron-LM.
        rl_config: RLConfig Configuration for reinforcement learning.
        generate_config: GenerateConfig Configuration for generation/inference.
        model_provider: Callable Function to provide the model instance.
        initialize_func: Callable Function to initialize the model and environment.
        tokenizer: BaseTokenizer Object to retrieve the tokenizer.
        get_megatron_module: Callable megatron_module from get_megatron_module.
        topk: int Number of top logits to keep (default: 10240).
        **kwargs: Additional parameters for base class argument passing.
    """

    def __init__(
            self,
            megatron_config: MegatronConfig,
            rl_config: RLConfig,
            generate_config: GenerateConfig,
            model_provider: Callable,
            initialize_func: Callable,
            tokenizer: BaseTokenizer = None,
            get_megatron_module: Callable = None,
            topk: int = 10240,
            **kwargs
    ):
        super().__init__(
            megatron_config,
            rl_config,
            generate_config,
            model_provider=model_provider,
            initialize_func=initialize_func,
            tokenizer=tokenizer,
            get_megatron_module=get_megatron_module,
            **kwargs
        )
        self.reference = None
        self.topk = topk

    def initialize(self):
        """Initialize the reference model and load checkpoint."""
        self.setup_distributed_rank()
        self.model = self.get_model(self.model_provider, self.model_type, wrap_with_ddp=False)

        if self.megatron_config.load is not None or self.megatron_config.pretrained_checkpoint is not None:
            self.megatron_config.iteration, self.megatron_config.num_floating_point_operations_so_far = self.load_checkpoint(
                self.model, None, None)
        else:
            self.megatron_config.iteration = 0
            self.megatron_config.num_floating_point_operations_so_far = 0

        self.reference = Reference(
            self.model,
            megatron_config=self.megatron_config,
            beta=self.rl_config.beta,
            mini_batch_size=self.rl_config.mini_batch_size,
            epochs=self.rl_config.epochs,
            shuffle_mini_batch=self.rl_config.shuffle_mini_batch,
            generate_config=self.generate_config,
            stage=self.megatron_config.stage,
            forward_backward_func=self.forward_backward_func,
            micro_batch_size=self.megatron_config.micro_batch_size,
            temperature=self.generate_config.sampling_config["temperature"],
            use_remove_padding=self.rl_config.use_remove_padding,
            use_dynamic_bsz=self.rl_config.use_dynamic_bsz,
            ref_max_packing_token_size=self.rl_config.ref_max_packing_token_size,
            ref_dynamic_max_batch_size=self.rl_config.ref_dynamic_max_batch_size,
            set_actual_seq_len=self.set_actual_seq_len,
            get_actual_seq_len=self.get_actual_seq_len,
            set_position_ids=self.set_position_ids,
            context_parallel_size=self.megatron_config.context_parallel_size
        )

    def init_transfer_dock(self, td, mm_td=None, sampling_transfer_dock=None, mm_sampling_transfer_dock=None):
        """Initialize transfer dock for data exchange."""
        self.td = td
        self.mm_td = mm_td
        self.sampling_transfer_dock = sampling_transfer_dock
        self.mm_sampling_transfer_dock = mm_sampling_transfer_dock

    def _prepare_kd_batch(self, batch_data: dict, indexes: list) -> dict:
        """
        Prepare batch data for KD training.
        
        This method constructs input_ids by concatenating prompts and labels (responses),
        similar to how the original 2.2.0 code handled it.
        
        Args:
            batch_data: Raw batch data from transfer dock
            indexes: Sample indices
            
        Returns:
            Prepared batch data with input_ids, responses, response_length
        """
        experience_count = len(indexes)
        pad_token_id = self.tokenizer.pad if self.tokenizer.pad else self.tokenizer.eod
        
        # Get unique prompt indices (one per n_samples_per_prompt)
        prompt_indexes = list(range(0, experience_count, self.rl_config.n_samples_per_prompt))
        
        prompts_data = batch_data['prompts'][prompt_indexes]
        prompt_length_data = batch_data['prompt_length'][prompt_indexes]
        prompts = truncate_rows(prompts_data, prompt_length_data)
        
        labels_data = batch_data['labels'][prompt_indexes]
        responses_pad_right = torch.tensor(labels_data)
        
        # Remove padding and split to list
        responses = remove_padding_and_split_to_list(
            responses_pad_right, 
            self.tokenizer.eod, 
            pad_token_id
        )
        responses_length = [torch.tensor([len(response)]) for response in responses]
        
        # Handle multimodal case
        if is_multimodal():
            prompts_data = batch_data['input_ids'][prompt_indexes].cpu().unbind()
        else:
            prompts_data = prompts
        
        # Expand prompts for n_samples_per_prompt
        prompts_expanded = []
        for prompt in prompts_data:
            for _ in range(self.rl_config.n_samples_per_prompt):
                prompts_expanded.append(copy.deepcopy(prompt))
        
        # Concatenate prompts and responses to form input_ids
        input_ids_list = []
        for prompt, response in zip(prompts_expanded, responses):
            response = response.to(prompt.device)
            input_ids_list.append(torch.cat((prompt, response), dim=0))
        
        # Pad input_ids
        input_ids = pad_sequence(
            input_ids_list,
            batch_first=True,
            padding_value=pad_token_id
        )
        
        # Get response lengths
        responses_length_tensor = torch.tensor(
            [len(r) for r in responses],
            dtype=torch.long,
            device=prompts_data[0].device if hasattr(prompts_data[0], 'device') else 'cpu'
        ).unsqueeze(1)
        
        # Update batch_data
        batch_data['responses'] = labels_data.to(input_ids.device)
        batch_data['response_length'] = responses_length_tensor
        batch_data['input_ids'] = input_ids.to(input_ids.device)
        
        return batch_data

    @mstx_timer_decorator
    def compute_ref_log_prob(self):
        """
        Compute reference model topk log probabilities.
        
        This method computes the teacher model's logits and extracts topk values
        and indices for knowledge distillation training.
        """
        experience_consumer_stage = 'ref_log_prob'
        # For KD, we need prompts and labels instead of responses
        experience_columns = ['prompts', 'prompt_length', 'labels']
        if is_multimodal():
            experience_columns.extend(['attention_mask', 'position_ids', 'input_ids_length'])
        
        experience_count = self.rl_config.ref_dispatch_size
        sorted_indexes = self.get_dp_range_indexes(
            experience_count, use_vllm=False
        ) if self.rl_config.guarantee_order else None

        start_time_defined = False
        while self.all_consumed(experience_consumer_stage, sorted_indexes) > 0:
            batch_data, index = self.dispatch_transfer_dock_data(
                experience_consumer_stage,
                experience_columns,
                experience_count,
                tp_size=self.megatron_config.tensor_model_parallel_size,
                cp_size=self.megatron_config.context_parallel_size,
                cp_algo=self.megatron_config.context_parallel_algo,
                indexes=sorted_indexes.pop(0) if self.rl_config.guarantee_order else None,
                get_n_samples=False
            )

            if not start_time_defined:
                start_time = time.time()
                start_time_defined = True
                ray.get(
                    self.td.update_metrics.remote(
                        "start_time/reference_model",
                        value=[round(start_time, 4)],
                        cumulate=True
                    )
                )
            
            if batch_data and index:
                # Prepare batch for KD
                batch_data = self._prepare_kd_batch(batch_data, index)
                
                # Compute log probabilities
                output, batch = self.reference.compute_log_prob(batch_data)

                if self.parallel_state.is_pipeline_last_stage(ignore_virtual=True):
                    # Only on last rank, should be on every tp rank
                    for idx, tensor in enumerate(output):
                        logger.info(f"KD Ref Micro-batch {idx}: logits size = {tuple(tensor.size())}")
                    
                    log_probs = torch.cat(output, dim=0)  # (bs, seq_size, vocab_size)
                    
                    # Extract topk logits and indices
                    topk_vals, topk_idx = torch.topk(log_probs, k=self.topk, dim=-1)
                    
                    # Truncate to actual sequence length
                    total_length = batch['prompt_length'] + batch['response_length']
                    log_probs_truncated = truncate_rows(topk_vals, total_length)
                    ref_topk_idx_truncated = truncate_rows(topk_idx, total_length)
                    
                    # Prepare output for KD training
                    # We also need to return the reconstructed responses and input_ids
                    output_dict = {
                        'responses': batch_data.get('responses_list', batch_data.get('responses')),
                        'input_ids': batch_data.get('input_ids_list', batch_data.get('input_ids')),
                        'response_length': batch_data.get('responses_length_list', batch_data.get('response_length')),
                        'ref_log_prob': log_probs_truncated,
                        'ref_topk_idx': ref_topk_idx_truncated
                    }
                    
                    self.collect_transfer_dock_data(output_dict, index)

                    end_time = time.time()
                    ray.get(
                        self.td.update_metrics.remote(
                            "timing/reference_model",
                            value=[round(end_time, 4), round(start_time, 4)],
                            cumulate=True
                        )
                    )

        parallel_state = get_parallel_state()
        use_vllm = False
        if (is_pipeline_last_stage(parallel_state, use_vllm) and 
            get_tensor_model_parallel_rank(parallel_state, use_vllm) == 0 and 
            self.parallel_state.get_context_parallel_rank() == 0):
            ref_end_time = time.time()
            ray.get(
                self.td.update_metrics.remote(
                    "end_time/reference",
                    value=[round(ref_end_time, 4)]
                )
            )
        logger.info("finish compute KD ref log prob with topk")


@ray.remote(resources={"NPU": 0.3})
class KDReferenceWorker(KDReferenceWorkerBase):
    """Ray remote wrapper for KDReferenceWorkerBase."""
    pass
