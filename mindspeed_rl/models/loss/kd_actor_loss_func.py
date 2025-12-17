# Copyright (c) 2025, HUAWEI CORPORATION.  All rights reserved.
"""
Knowledge Distillation (KD) Actor Loss Function.

This module implements the topk logits knowledge distillation loss for training
a student model to mimic a teacher model's output distribution.
"""
from typing import Dict, Tuple

import torch
from torch.nn import functional as F

from mindspeed_rl.models.loss.loss_func_factory import LossFuncFactory
from mindspeed_rl.models.loss.base_loss_func import BaseLossFunc
from mindspeed_rl.utils.utils import generate_mask
from mindspeed_rl.utils.utils import MsProbe


@LossFuncFactory.register_loss('ray_kd', 'actor')
class KDActorLossFunc(BaseLossFunc):
    """
    Knowledge Distillation Actor Loss Function.
    
    This loss function computes the KL divergence between the student model's
    output distribution and the teacher model's topk logits distribution.
    
    The teacher model only provides topk logits and indices to reduce memory
    and communication overhead. The remaining probability mass is distributed
    uniformly across non-topk tokens.
    """
    
    def __init__(self):
        super().__init__()
        self.topk = 10240  # Default topk value
        self.vocab_size = 151936  # Default vocab size for Qwen models
        self.temperature = 1.0  # Distillation temperature
    
    def add_loss_meta_info(self, meta_info: Dict):
        """Add meta information for loss computation."""
        if meta_info is None:
            return
        if "topk" in meta_info.keys():
            self.topk = int(meta_info["topk"])
        if "vocab_size" in meta_info.keys():
            self.vocab_size = int(meta_info["vocab_size"])
        if "temperature" in meta_info.keys():
            self.temperature = float(meta_info["temperature"])
        if "kl_ctrl" in meta_info.keys():
            self.kl_ctrl = meta_info["kl_ctrl"]
    
    @staticmethod
    def _get_kd_loss_input(batch: Dict[str, torch.Tensor]):
        """Extract inputs needed for KD loss computation."""
        if 'responses' not in batch:
            raise ValueError("The responses is None")
        
        ref_log_prob = batch.get('ref_log_prob', None)
        ref_topk_idx = batch.get('ref_topk_idx', None)
        
        if ref_log_prob is None or ref_topk_idx is None:
            raise ValueError("ref_log_prob and ref_topk_idx are required for KD loss")
        
        return ref_log_prob, ref_topk_idx
    
    def _reconstruct_teacher_logprobs(
        self,
        ref_log_prob: list,
        ref_topk_idx: list,
        batch: Dict[str, torch.Tensor],
        device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Reconstruct full vocabulary log probabilities from topk logits.
        
        For tokens not in topk, we distribute the remaining probability mass
        uniformly across all non-topk tokens.
        
        Args:
            ref_log_prob: List of topk logits tensors from teacher model
            ref_topk_idx: List of topk indices tensors from teacher model
            batch: Batch data containing prompt and response lengths
            device: Target device for tensors
            
        Returns:
            all_logp: Full vocabulary log probabilities (mbs, max_trunc_len, vocab_size)
            response_mask: Mask for valid response tokens (mbs, max_trunc_len)
        """
        mbs = len(ref_log_prob)
        topk = self.topk
        vocab_size = self.vocab_size
        
        # Find max truncated length (in tokens)
        max_trunc_len = max(t.numel() // topk for t in ref_log_prob)
        
        # Pre-allocate result tensors
        ref_logits_org = torch.full(
            (mbs, max_trunc_len, topk), 
            float('-inf'), 
            device=device
        )
        ref_topk_idx_org = torch.zeros(
            (mbs, max_trunc_len, topk), 
            dtype=torch.long, 
            device=device
        )
        response_mask = torch.zeros(
            mbs, max_trunc_len, 
            dtype=torch.bool, 
            device=device
        )
        
        # Fill in the list contents
        for i in range(mbs):
            L = ref_log_prob[i].numel() // topk  # Actual token count
            ref_logits_org[i, :L] = ref_log_prob[i].view(L, topk).to(device)
            ref_topk_idx_org[i, :L] = ref_topk_idx[i].view(L, topk).to(device)
            
            prompt_length = int(batch['prompt_length'][i])
            response_length = int(batch['response_length'][i])
            response_mask[i, 0:prompt_length + response_length - 1] = True
        
        # Convert topk logits to log probabilities
        ref_logp = ref_logits_org.log_softmax(dim=-1)  # (mbs, max_trunc_len, topk)
        ref_probs = ref_logp.exp()  # (mbs, max_trunc_len, topk)
        
        # Prepare mean probability for non-topk tokens
        sum_topk = ref_probs.sum(dim=-1, keepdim=True)  # (mbs, max_trunc_len, 1)
        remain_prob = 1.0 - sum_topk  # Remaining probability for non-topk tokens
        mean_prob = remain_prob.clamp_min(1e-8) / (vocab_size - topk)
        mean_logp = mean_prob.log()  # Convert to log-prob
        
        # Pre-allocate final result with mean log-prob
        all_logp = mean_logp.expand(-1, -1, vocab_size).clone()  # (mbs, max_trunc_len, vocab_size)
        
        # Write back topk log-probs
        for i in range(mbs):
            L = ref_log_prob[i].numel() // topk
            if L == 0:
                continue
            # Get (L, topk) block for this sample
            idx = ref_topk_idx_org[i, :L]  # (L, topk)
            src = ref_logp[i, :L]  # (L, topk)
            # Clamp indices to prevent out-of-bounds
            idx = idx.clamp(0, vocab_size - 1)
            # Get (L, vocab_size) slice for this sample
            cur = all_logp[i, :L]  # (L, vocab_size)
            # Use out-of-place scatter to reassign
            all_logp[i, :L] = cur.scatter(dim=-1, index=idx, src=src)
        
        return all_logp, response_mask
    
    def compute_loss(
        self,
        output: torch.Tensor,
        batch: Dict[str, torch.Tensor],
        forward_only=False,
        non_loss_data=True,
        **kwargs
    ) -> Tuple[torch.Tensor, Dict]:
        """
        Compute the knowledge distillation loss.
        
        Args:
            output: Model output logits
            batch: Batch data containing teacher logits and indices
            forward_only: If True, only compute log probabilities without loss
            non_loss_data: Whether to return non-loss data
            **kwargs: Additional arguments
            
        Returns:
            loss: KD loss value
            stats: Dictionary of statistics
        """
        if forward_only:
            log_probs, _ = super().compute_log_probs(output=output, batch=batch, **kwargs)
            return log_probs
        
        # Compute student log probabilities (full vocabulary)
        log_probs, entropy = super().compute_log_probs(
            output=output, 
            batch=batch, 
            skip_entropy=False, 
            **kwargs
        )
        
        # Get teacher topk logits and indices
        ref_log_prob, ref_topk_idx = self._get_kd_loss_input(batch=batch)
        
        device = log_probs.device
        
        # Reconstruct full teacher log probabilities from topk
        teacher_logp, response_mask = self._reconstruct_teacher_logprobs(
            ref_log_prob, ref_topk_idx, batch, device
        )
        
        # Compute KD loss
        kd_loss, kl_mean_loss = self._compute_kd_loss(
            log_probs, teacher_logp, response_mask
        )
        
        # Handle dynamic batch size
        use_dynamic_bsz = kwargs.get('use_dynamic_bsz', False)
        actual_micro_batch_size = kwargs.get('actual_micro_batch_size', None)
        if use_dynamic_bsz and not forward_only:
            loss = kd_loss * (batch['responses'].size(0) / actual_micro_batch_size)
        else:
            loss = kd_loss
        
        # Save data for debugging/analysis
        data_tobe_saved = {
            "log_prob": log_probs,
            "ref_log_prob": ref_log_prob,
            "loss": kd_loss,
            "kl_loss": kl_mean_loss,
        }
        MsProbe.save_data(data_tobe_saved)
        
        stats = {
            'actor/kd_loss': abs(kd_loss.detach().item()),
            'actor/kl_loss': kl_mean_loss.detach().item(),
        }
        
        return loss, stats
    
    @staticmethod
    def _compute_kd_loss(
        student_logp: torch.Tensor,
        teacher_logp: torch.Tensor,
        response_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute KL divergence loss between student and teacher distributions.
        
        Args:
            student_logp: Student model log probabilities (B, L, V)
            teacher_logp: Teacher model log probabilities (B, L, V)
            response_mask: Mask for valid tokens (B, L)
            
        Returns:
            kd_loss: Total KD loss (for gradient)
            kl_mean_loss: Mean KL loss per token (for logging)
        """
        valid_mask = response_mask.bool()
        num_valid = valid_mask.sum()
        
        if num_valid == 0:
            # No valid tokens, return zero loss with gradient
            return (
                torch.tensor(0., device=student_logp.device, requires_grad=True),
                torch.tensor(0., device=student_logp.device)
            )
        
        # Flatten to (B*L, V)
        flat_student_logp = student_logp.view(-1, student_logp.size(-1))
        flat_teacher_logp = teacher_logp.view(-1, teacher_logp.size(-1))
        
        # Get indices of valid tokens
        b_idx, s_idx = response_mask.bool().nonzero(as_tuple=True)
        flat_idx = b_idx * student_logp.size(1) + s_idx
        
        # Gather valid tokens
        student_logp_valid = flat_student_logp.index_select(0, flat_idx)
        teacher_logp_valid = flat_teacher_logp.index_select(0, flat_idx)
        
        # Compute KL divergence: KL(teacher || student)
        # = sum(teacher_prob * (teacher_logp - student_logp))
        kl = F.kl_div(
            F.log_softmax(student_logp_valid, dim=-1),
            F.softmax(teacher_logp_valid, dim=-1),
            reduction='sum'
        )
        
        kl_mean_loss = kl / flat_idx.size(0)
        kd_loss = kl
        
        return kd_loss, kl_mean_loss
