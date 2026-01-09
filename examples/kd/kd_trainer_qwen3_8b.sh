#!/bin/bash
# Copyright (c) 2025, HUAWEI CORPORATION. All rights reserved.
#
# Knowledge Distillation Training Script
# Qwen3-32B (Teacher) -> Qwen3-8B (Student)
#
# Usage:
#   bash examples/kd/kd_trainer_qwen3_8b.sh

set -e

export CUDA_DEVICE_MAX_CONNECTIONS=1
export HCCL_CONNECT_TIMEOUT=1200

WORK_DIR=$(dirname $(dirname $(dirname $(realpath $0))))

STUDENT_CKPT_PATH="./qwen3_8b_ckpt"
STUDENT_TP=1
STUDENT_PP=4
STUDENT_NPUS=4

TEACHER_CKPT_PATH="./qwen3_32b_ckpt"
TEACHER_TP=2
TEACHER_PP=8
TEACHER_NPUS=16

TOKENIZER_PATH="./Qwen3-32B"
DATA_PATH="./dataset/kd_data"
SAVE_PATH="./qwen3_8b_ckpt_kd"

TRAIN_ITERS=1000
SAVE_INTERVAL=100
GLOBAL_BATCH_SIZE=64
SEQ_LENGTH=8192

TOPK=10240
VOCAB_SIZE=151936

python -m cli.train_kd --config-name=kd_qwen3_8b \
    megatron_training.tokenizer_name_or_path=${TOKENIZER_PATH} \
    megatron_training.data_path=${DATA_PATH} \
    megatron_training.global_batch_size=${GLOBAL_BATCH_SIZE} \
    megatron_training.seq_length=${SEQ_LENGTH} \
    megatron_training.train_iters=${TRAIN_ITERS} \
    megatron_training.save_interval=${SAVE_INTERVAL} \
    actor_config.load=${STUDENT_CKPT_PATH} \
    actor_config.save=${SAVE_PATH} \
    actor_config.tensor_model_parallel_size=${STUDENT_TP} \
    actor_config.pipeline_model_parallel_size=${STUDENT_PP} \
    ref_config.load=${TEACHER_CKPT_PATH} \
    ref_config.tensor_model_parallel_size=${TEACHER_TP} \
    ref_config.pipeline_model_parallel_size=${TEACHER_PP} \
    rl_config.actor_resource.num_npus=${STUDENT_NPUS} \
    rl_config.reference_resource.num_npus=${TEACHER_NPUS} \
    kd_config.topk=${TOPK} \
    kd_config.vocab_size=${VOCAB_SIZE}