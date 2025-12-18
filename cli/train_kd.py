# Copyright (c) 2025, HUAWEI CORPORATION. All rights reserved.
"""
Knowledge Distillation (KD) Training Entry Point.

This script implements topk logits knowledge distillation training where a student
model learns to mimic a teacher model's output distribution. The teacher model
outputs topk logits to reduce memory and communication overhead.

Key differences from GRPO:
- No sequence generation (uses pre-existing labels)
- No reward computation
- No advantage estimation
- Direct KL divergence minimization between student and teacher
"""
import os
from datetime import timedelta
from pathlib import Path
from typing import Dict
import sys

import hydra
import ray
import torch
import yaml

from mindspeed_rl.config_cls.validate_config import validate_rl_args
from mindspeed_rl.utils import get_tokenizer
from mindspeed_rl.datasets.build_dataset import build_train_valid_test_datasets
from mindspeed_rl.utils import seed_all
from mindspeed_rl.utils.utils import MsProbe, get_node_nums
from mindspeed_rl.utils.loggers import Loggers
from mindspeed_rl.utils.utils import parse_args_from_config, init_torch_compile
from mindspeed_rl.config_cls.megatron_config import MegatronConfig
from mindspeed_rl.config_cls.rl_config import RLConfig
from mindspeed_rl.config_cls.generate_config import GenerateConfig
from mindspeed_rl.config_cls.mindstudio_config import ProfilerConfig, MsprobeConfig
from mindspeed_rl.datasets.prompt_dataset import PromptDataset
from mindspeed_rl.datasets.dataloader import PromptDataLoader
from mindspeed_rl.trainer.kd_trainer_hybrid import RayKDTrainer
from mindspeed_rl.workers.actor_hybrid_worker import ActorHybridWorker
from mindspeed_rl.workers.kd_reference_worker import KDReferenceWorker

cur_file_dir = Path(__file__).absolute().parent.parent
logger = Loggers("kd_train")


@ray.remote
def train(config):
    """
    Main training function for Knowledge Distillation.
    
    Args:
        config: Hydra configuration dictionary
    """
    actor_config, ref_config, rl_config, generate_config, profiler_config, msprobe_config, kd_config = parse_training_config(config).values()
    
    if hasattr(config['megatron_training'], "ai_framework") and config['megatron_training']['ai_framework'] == "mindspore":
        from mindspeed_rl.workers.scheduler.launcher_ms import RayActorGroupMs as RayActorGroup
    else:
        from mindspeed_rl.workers.scheduler.launcher import RayActorGroup
 
    MsProbe.config_init(msprobe_config)
    MsProbe.save_configs({
        'actor': actor_config.dict(),
        'ref': ref_config.dict(),
        'rl': rl_config.dict(),
        'generate': generate_config.dict(),
        'kd': kd_config
    })

    tokenizer = get_tokenizer(
        tokenizer_model=actor_config.tokenizer_name_or_path,
        prompt_type=actor_config.prompt_type, 
        prompt_type_path=actor_config.prompt_type_path
    )

    logger.info('start async initializing ray actor groups for KD training')

    # Initialize student model (actor) worker
    actor_worker = RayActorGroup(
        worker=ActorHybridWorker,
        placement_group=None,
        megatron_config=actor_config,
        rl_config=rl_config,
        generate_config=generate_config,
        model_provider=get_student_model_provider(config),
        tokenizer=tokenizer,
        initialize_func=initialize_megatron,
        get_megatron_module=get_megatron_module,
        global_batch_size=actor_config.global_batch_size * rl_config.n_samples_per_prompt
    ).initialize()

    # Initialize teacher model (reference) worker with topk support
    reference_worker = RayActorGroup(
        worker=KDReferenceWorker,
        placement_group=None,
        megatron_config=ref_config,
        rl_config=rl_config,
        generate_config=generate_config,
        model_provider=get_teacher_model_provider(config),
        tokenizer=tokenizer,
        initialize_func=initialize_megatron,
        get_megatron_module=get_megatron_module,
        global_batch_size=actor_config.global_batch_size * rl_config.n_samples_per_prompt,
        topk=kd_config.get('topk', 10240)
    ).initialize()

    # Build dataset
    train_ds, _, _ = build_train_valid_test_datasets(
        data_prefix=[actor_config.data_path, ],
        splits_string=actor_config.split,
        seq_length=actor_config.seq_length,
        train_valid_test_num_samples=[
            actor_config.train_iters * actor_config.global_batch_size, 0, 0
        ],
        seed=actor_config.seed,
        dataset_cls=PromptDataset,
        extra_param=actor_config
    )
    logger.info('after dataset is built')

    actor_worker.wait_all_ref_objs_run_over()

    consumed_train_samples = actor_worker.get_consumed_train_samples()

    data_loader = PromptDataLoader(
        train_ds, actor_config.global_batch_size,
        actor_config.num_workers, actor_config.seed, actor_config.dataset_additional_keys,
        actor_config.no_shuffle
    )
    data_iters = iter(data_loader)
    [next(data_iters) for _ in range(consumed_train_samples // actor_config.global_batch_size)]

    logger.info('after dataloader is built')

    reference_worker.wait_all_ref_objs_run_over()

    # Create KD trainer
    trainer = RayKDTrainer(
        actor_worker,
        reference_worker,
        tokenizer=tokenizer,
        global_batch_size=actor_config.global_batch_size,
        micro_batch_size=rl_config.adv_dispatch_size,
        train_iters=actor_config.train_iters,
        save_interval=actor_config.save_interval,
        dataset_additional_keys=actor_config.dataset_additional_keys,
        topk=kd_config.get('topk', 10240),
        vocab_size=kd_config.get('vocab_size', 151936),
        **rl_config.dict()
    )

    trainer.fit(data_iters)
    logger.info("KD training process completed successfully!")


def parse_training_config(config: Dict):
    """
    Parse training configuration for KD.
    
    Args:
        config: Input global configuration dictionary.
        
    Returns:
        Dictionary containing actor_config, ref_config, rl_config, 
        generate_config, profiler_config, msprobe_config, kd_config.
    """
    actor_config = MegatronConfig(
        {**config.get("megatron_training"), **config.get("actor_config")},
        config.get('model')
    )
    rl_config = RLConfig(config.get("rl_config"))

    # Reference (teacher) model config
    ref_config = MegatronConfig(
        {**config.get("megatron_training"), **config.get("ref_config")},
        config.get('ref_model', config.get('model'))
    )

    generate_config = GenerateConfig(config.get("generate_config"))

    # Validate configs (skip reward validation for KD)
    # validate_rl_args(actor_config, ref_config, None, rl_config, generate_config)

    profiler_config = {
        "integrated": ProfilerConfig(
            config.get("profiler_config", {}).get("integrated", {}),
            role="integrated"
        ),
    }

    msprobe_config = MsprobeConfig(
        config.get("msprobe_config", {}),
        role="integrated"
    )

    # KD-specific configuration
    kd_config = config.get("kd_config", {})
    if not kd_config:
        kd_config = {
            'topk': 10240,
            'vocab_size': 151936,
            'temperature': 1.0
        }

    return {
        "actor_config": actor_config,
        "ref_config": ref_config,
        "rl_config": rl_config,
        "generate_config": generate_config,
        "profiler_config": profiler_config,
        "msprobe_config": msprobe_config,
        "kd_config": kd_config
    }


def get_megatron_module():
    """Get Megatron module functions."""
    from megatron.core import parallel_state
    from megatron.core import DistributedDataParallel
    from megatron.core.optimizer import get_megatron_optimizer
    from megatron.training.checkpointing import load_checkpoint, save_checkpoint
    from megatron.training.training import get_optimizer_param_scheduler
    from megatron.training import get_args
    from megatron.core.pipeline_parallel import get_forward_backward_func
    from megatron.core import DistributedDataParallel as LocalDDP
    from megatron.core.transformer.module import Float16Module
    from megatron.training.training import get_model, unwrap_model
    from megatron.core.distributed.distributed_data_parallel_config import DistributedDataParallelConfig
    from megatron.core.tensor_parallel.cross_entropy import vocab_parallel_cross_entropy
    from megatron.training.training import setup_model_and_optimizer
    from megatron.core.enums import ModelType
    from megatron.core.distributed import finalize_model_grads
    from mindspeed.utils import set_actual_seq_len, set_position_ids, get_actual_seq_len
    from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
    from megatron.core.optimizer.optimizer import Float16OptimizerWithFloat16Params

    return {
        'parallel_state': parallel_state,
        'get_model': get_model,
        'get_megatron_optimizer': get_megatron_optimizer,
        'get_optimizer_param_scheduler': get_optimizer_param_scheduler,
        'load_checkpoint': load_checkpoint,
        'save_checkpoint': save_checkpoint,
        'get_args': get_args,
        'get_forward_backward_func': get_forward_backward_func,
        'float16_module': Float16Module,
        'unwrap_model': unwrap_model,
        'local_ddp': LocalDDP,
        'distributed_data_parallel_config': DistributedDataParallelConfig,
        'vocab_parallel_cross_entropy': vocab_parallel_cross_entropy,
        'setup_model_and_optimizer': setup_model_and_optimizer,
        'model_type': ModelType,
        'distributed_data_parallel': DistributedDataParallel,
        'finalize_model_grads': finalize_model_grads,
        'set_actual_seq_len': set_actual_seq_len,
        'get_actual_seq_len': get_actual_seq_len,
        'set_position_ids': set_position_ids,
        'distributed_optimizer': DistributedOptimizer,
        'float16_optimizer_with_float16_params': Float16OptimizerWithFloat16Params
    }


def get_student_model_provider(config):
    """
    Get the student model provider function.
    
    This can be customized based on the student model architecture.
    Default is GPT model, but can be overridden for hybrid models like Mamba.
    """
    student_model_type = config.get("kd_config", {}).get("student_model_type", "gpt")
    
    if student_model_type == "mamba":
        return hybrid_model_provider
    else:
        return gpt_model_provider


def get_teacher_model_provider(config):
    """
    Get the teacher model provider function.
    
    This can be customized based on the teacher model architecture.
    """
    teacher_model_type = config.get("kd_config", {}).get("teacher_model_type", "gpt")
    
    if teacher_model_type == "mamba":
        return hybrid_model_provider
    else:
        return gpt_model_provider


def gpt_model_provider(pre_process, post_process):
    """
    Build GPT model.
    
    Args:
        pre_process: Set to true if you need to compute embeddings.
        post_process: Set to true if you need to compute output logits/loss.
        
    Returns:
        GPTModel instance
    """
    from megatron.training import get_args
    from megatron.core.models.gpt import GPTModel
    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec
    from megatron.core.transformer.spec_utils import import_module
    from megatron.training.arguments import core_transformer_config_from_args
    
    args = get_args()
    logger.info('building GPT model for KD...')
    
    config = core_transformer_config_from_args(args)

    if args.spec is not None:
        transformer_layer_spec = import_module(args.spec)
    else:
        transformer_layer_spec = get_gpt_layer_local_spec(
            args.num_experts, 
            args.moe_grouped_gemm, 
            qk_layernorm=args.qk_layernorm
        )

    model = GPTModel(
        config=config,
        transformer_layer_spec=transformer_layer_spec,
        vocab_size=args.padded_vocab_size,
        max_sequence_length=args.max_position_embeddings,
        pre_process=pre_process,
        post_process=post_process,
        fp16_lm_cross_entropy=args.fp16_lm_cross_entropy,
        parallel_output=True,
        share_embeddings_and_output_weights=not args.untie_embeddings_and_output_weights,
        position_embedding_type=args.position_embedding_type,
        rotary_percent=args.rotary_percent,
        seq_len_interpolation_factor=args.rotary_seq_len_interpolation_factor
    )

    return model


def hybrid_model_provider(pre_process, post_process):
    """
    Build Mamba/Hybrid model for KD training.
    
    Args:
        pre_process: Set to true if you need to compute embeddings.
        post_process: Set to true if you need to compute output logits/loss.
        
    Returns:
        MambaModel instance
    """
    from megatron.training import get_args
    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec
    from megatron.core.transformer.spec_utils import import_module
    from megatron.training.arguments import core_transformer_config_from_args
    from megatron.core.models.mamba import MambaModel
    from megatron.training import print_rank_0
    from mindspeed_llm import megatron_adaptor
    
    args = get_args()
    logger.info('building Mamba&Qwen3 hybrid model for KD...')
    
    config = core_transformer_config_from_args(args)

    if args.spec is not None:
        mamba_stack_spec = import_module(args.spec)
    else:
        mamba_stack_spec = get_gpt_layer_local_spec(
            args.num_experts, 
            args.moe_grouped_gemm, 
            qk_layernorm=args.qk_layernorm
        )

    model = MambaModel(
        config=config,
        mamba_stack_spec=mamba_stack_spec,
        vocab_size=args.padded_vocab_size,
        max_sequence_length=args.max_position_embeddings,
        mamba_ssm_ngroups=args.mamba_ngroups,
        pre_process=pre_process,
        hybrid_attention_ratio=args.hybrid_attention_ratio,
        hybrid_mlp_ratio=args.hybrid_mlp_ratio,
        hybrid_override_pattern=args.hybrid_override_pattern,
        post_process=post_process,
        fp16_lm_cross_entropy=args.fp16_lm_cross_entropy,
        parallel_output=True,
        share_embeddings_and_output_weights=not args.untie_embeddings_and_output_weights,
        position_embedding_type=args.position_embedding_type,
        rotary_percent=args.rotary_percent,
        rotary_base=args.rotary_base
    )

    for name, param in model.named_parameters():
        if 'mlp' in name:
            param.requires_grad = False
        else:
            param.requires_grad = True
            print_rank_0(f"trainable parameter: {name}")

    return model


def initialize_megatron(
        extra_args_provider=None,
        args_defaults={},
        ignore_unknown_args=False,
        allow_no_cuda=False,
        skip_mpu_initialization=False,
        get_embedding_ranks=None,
        get_position_embedding_ranks=None,
        config=None,
):
    """
    Initialize Megatron environment.
    
    Set global variables, initialize distributed, and set autoresume and random seeds.
    """
    origin_sys_argv = sys.argv
    sys.argv = [sys.argv[0]]
    parse_args_from_config(config)

    # Initialize torch.compile global variables
    init_torch_compile(torch.compile)
    
    from mindspeed_llm.training.arguments import parse_args_decorator
    import megatron

    args = megatron.training.arguments.parse_args()
    sys.argv = origin_sys_argv

    if not allow_no_cuda:
        if not torch.cuda.is_available():
            raise ValueError("Megatron requires CUDA.")

    from megatron.core import parallel_state
    from megatron.training import get_args
    from megatron.training.arguments import validate_args
    from megatron.training.checkpointing import load_args_from_checkpoint
    from megatron.training.global_vars import set_global_variables
    from megatron.training.initialize import _set_random_seed, \
        _init_autoresume, _compile_dependencies, \
        _initialize_tp_communicators

    if args.use_checkpoint_args or args_defaults.get("use_checkpoint_args", False):
        if args.load is None:
            raise ValueError("--use-checkpoints-args requires --load argument.")
        load_args_from_checkpoint(args)

    validate_args(args, args_defaults)
    set_global_variables(args)

    from mindspeed.core.tensor_parallel.lcal_coc.user_config import initialize_coc_from_cfg
    initialize_coc_from_cfg(args)
    
    if args.npu_deterministic:
        seed_all(args.seed)
        logger.info("deterministic computing is applied for npu.")

    def finish_mpu_init():
        args = get_args()
        from mindspeed_rl.utils import coc_config
        _initialize_distributed(get_embedding_ranks, get_position_embedding_ranks)

        if args.rank == 0:
            logger.info("> setting random seeds to {} ...".format(args.seed))
        _set_random_seed(args.seed, args.data_parallel_random_init)
        
        if args.use_ascend_mc2:
            from mindspeed.core.tensor_parallel.ascend_turbo.initialize import initialize_cfg_from_args
            initialize_cfg_from_args(args)

    if skip_mpu_initialization:
        return None

    args = get_args()
    from mindspeed_rl.utils import coc_config
    
    if args.lazy_mpu_init:
        args.use_cpu_initialization = True
        parallel_state.set_tensor_model_parallel_world_size(args.tensor_model_parallel_size)
        parallel_state.set_tensor_model_parallel_rank(args.rank)
        return finish_mpu_init
    else:
        finish_mpu_init()
        _init_autoresume()
        _compile_dependencies()

        if args.tp_comm_overlap:
            _initialize_tp_communicators()

        return None


def _initialize_distributed(get_embedding_ranks, get_position_embedding_ranks):
    """Initialize torch.distributed and core model parallel."""
    from megatron.core import parallel_state
    from megatron.training import get_args
    
    args = get_args()
    device_count = torch.cuda.device_count()
    
    if torch.distributed.is_initialized():
        if args.rank == 0:
            logger.info("torch distributed is already initialized, skipping initialization...")
        args.rank = torch.distributed.get_rank()
        args.world_size = torch.distributed.get_world_size()
    else:
        if args.rank == 0:
            logger.info("> initializing torch distributed...")
        
        if device_count > 0:
            if args.stage in ["ray_ppo", "ray_online_dpo", "ray_grpo", "ray_dapo", "ray_kd"]:
                allocated_device = int(ray.get_runtime_context().get_accelerator_ids()["NPU"][0])
                torch.cuda.set_device(allocated_device)
            else:
                device = args.rank % device_count
                if args.local_rank is not None:
                    if args.local_rank != device:
                        raise ValueError("expected local-rank to be the same as rank % device-count.")
                else:
                    args.local_rank = device
                torch.cuda.set_device(device)
        
        torch.distributed.init_process_group(
            backend=args.distributed_backend,
            world_size=args.world_size,
            rank=args.rank,
            timeout=timedelta(minutes=args.distributed_timeout_minutes),
        )

    if device_count > 0:
        if parallel_state.model_parallel_is_initialized():
            logger.info("model parallel is already initialized")
        else:
            parallel_state.initialize_model_parallel(
                args.tensor_model_parallel_size,
                args.pipeline_model_parallel_size,
                args.virtual_pipeline_model_parallel_size,
                args.pipeline_model_parallel_split_rank,
                pipeline_model_parallel_comm_backend=args.pipeline_model_parallel_comm_backend,
                context_parallel_size=args.context_parallel_size,
                hierarchical_context_parallel_sizes=args.hierarchical_context_parallel_sizes,
                expert_model_parallel_size=args.expert_model_parallel_size,
                num_distributed_optimizer_instances=args.num_distributed_optimizer_instances,
                expert_tensor_parallel_size=args.expert_tensor_parallel_size,
                distributed_timeout_minutes=args.distributed_timeout_minutes,
                nccl_communicator_config_path=args.nccl_communicator_config_path,
                order='tp-cp-ep-dp-pp' if not args.use_tp_pp_dp_mapping else 'tp-cp-ep-pp-dp',
                encoder_tensor_model_parallel_size=args.encoder_tensor_model_parallel_size,
                encoder_pipeline_model_parallel_size=args.encoder_pipeline_model_parallel_size,
                get_embedding_ranks=get_embedding_ranks,
                get_position_embedding_ranks=get_position_embedding_ranks,
                create_gloo_process_groups=args.enable_gloo_process_groups,
            )
            if args.rank == 0:
                logger.info(
                    f"> initialized tensor model parallel with size "
                    f"{parallel_state.get_tensor_model_parallel_world_size()}"
                )
                logger.info(
                    f"> initialized pipeline model parallel with size "
                    f"{parallel_state.get_pipeline_model_parallel_world_size()}"
                )


@hydra.main(config_path='../configs', config_name='kd_qwen3_8b', version_base=None)
def main(config):
    """Main entry point for KD training."""
    if not ray.is_initialized():
        logger.info('start initializing local ray cluster')
        rl_config = RLConfig(config.get("rl_config"))
        with open(os.path.join(cur_file_dir, rl_config.runtime_env_path)) as file:
            runtime_env = yaml.safe_load(file)
        generate_config = GenerateConfig(config.get("generate_config"))
        enable_expert_parallel = getattr(generate_config, "enable_expert_parallel", None)
        if enable_expert_parallel:
            runtime_env["env_vars"]["VLLM_DP_SIZE"] = str(generate_config.infer_expert_parallel_size)
        runtime_env["env_vars"]["IS_MULTIMODAL"] = str(rl_config.is_multimodal)
        logger.info(f"ray init with runtime_env: {runtime_env}")
        ray.init(runtime_env=runtime_env)

    ray.get(train.remote(config))


if __name__ == '__main__':
    main()
