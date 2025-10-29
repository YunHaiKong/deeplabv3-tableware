#!/bin/bash

# 优化训练脚本
# 使用增强的数据增强、改进的损失函数和学习率策略

python train_optimized.py \
    --backbone resnet \
    --lr 1e-4 \
    --workers 4 \
    --epochs 100 \
    --batch-size 8 \
    --gpu-ids 0 \
    --checkname deeplab-optimized-resnet \
    --eval-interval 1 \
    --dataset canju \
    --loss-type ce_dice \
    --optimizer adamw \
    --lr-scheduler cosine_warm \
    --warmup-epochs 5 \
    --use-balanced-weights \
    --base-size 512 \
    --crop-size 512 \
    --patience 20 \
    --grad-clip 1.0 \
    --weight-decay 1e-4