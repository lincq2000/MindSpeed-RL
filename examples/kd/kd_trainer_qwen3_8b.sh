#!/bin/bash
# Copyright (c) 2025, HUAWEI CORPORATION. All rights reserved.
#
# Knowledge Distillation Training Script for Qwen3-8B
#
# This script demonstrates how to run topk logits knowledge distillation
# where a student model (e.g., Mamba hybrid) learns from a teacher model (e.g., GPT).
#
# Usage:
#   bash examples/kd/kd_trainer_qwen3_8b.sh

set -e

# Configuration
export CUDA_DEVICE_MAX_CONNECTIONS=1
export HCCL_CONNECT_TIMEOUT=1200

# Paths - modify these according to your environment
WORK_DIR=$(dirname $(dirname $(dirname $(realpath $0))))
STUDENT_CKPT_PATH="/path/to/student/checkpoint"
TEACHER_CKPT_PATH="/path/to/teacher/checkpoint"
TOKENIZER_PATH="/path/to/tokenizer"
DATA_PATH="/path/to/training/data"
SAVE_PATH="/path/to/save/checkpoint"

# Training parameters
TRAIN_ITERS=1000
SAVE_INTERVAL=100
GLOBAL_BATCH_SIZE=8
MICRO_BATCH_SIZE=1
SEQ_LENGTH=8192

# Distributed parameters
TENSOR_PARALLEL_SIZE=1
PIPELINE_PARALLEL_SIZE=1
CONTEXT_PARALLEL_SIZE=1

# KD specific parameters
TOPK=10240
VOCAB_SIZE=151936
TEMPERATURE=1.0

# Model type: "gpt" or "mamba"
STUDENT_MODEL_TYPE="mamba"
TEACHER_MODEL_TYPE="gpt"

echo "Starting Knowledge Distillation Training..."
echo "Student model: ${STUDENT_MODEL_TYPE}"
echo "Teacher model: ${TEACHER_MODEL_TYPE}"
echo "TopK: ${TOPK}"

# Run training
python -m cli.train_kd \
    megatron_training.stage=ray_kd \
    megatron_training.seed=42 \
    megatron_training.bf16=true \
    megatron_training.tensor_model_parallel_size=${TENSOR_PARALLEL_SIZE} \
    megatron_training.pipeline_model_parallel_size=${PIPELINE_PARALLEL_SIZE} \
    megatron_training.context_parallel_size=${CONTEXT_PARALLEL_SIZE} \
    megatron_training.seq_length=${SEQ_LENGTH} \
    megatron_training.train_iters=${TRAIN_ITERS} \
    megatron_training.save_interval=${SAVE_INTERVAL} \
    megatron_training.global_batch_size=${GLOBAL_BATCH_SIZE} \
    megatron_training.micro_batch_size=${MICRO_BATCH_SIZE} \
    megatron_training.data_path=${DATA_PATH} \
    megatron_training.tokenizer_name_or_path=${TOKENIZER_PATH} \
    megatron_training.save=${SAVE_PATH} \
    actor_config.load=${STUDENT_CKPT_PATH} \
    ref_config.load=${TEACHER_CKPT_PATH} \
    rl_config.n_samples_per_prompt=1 \
    rl_config.mini_batch_size=${GLOBAL_BATCH_SIZE} \
    rl_config.use_integrated_worker=false \
    rl_config.guarantee_order=true \
    kd_config.topk=${TOPK} \
    kd_config.vocab_size=${VOCAB_SIZE} \
    kd_config.temperature=${TEMPERATURE} \
    kd_config.student_model_type=${STUDENT_MODEL_TYPE} \
    kd_config.teacher_model_type=${TEACHER_MODEL_TYPE}

echo "Knowledge Distillation Training completed!"
