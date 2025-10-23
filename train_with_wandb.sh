#!/bin/bash
# WandB 연동 학습 스크립트

echo "=== Motion Diffusion Model 학습 (WandB 연동) ==="

# WandB 프로젝트 설정
export WANDB_PROJECT="motion-diffusion-model"
export WANDB_ENTITY="your-username"  # 본인 WandB 계정명으로 변경

# 학습 시작
python -m train.train_mdm \
    --save_dir ./save/humanml_wandb_test \
    --dataset humanml \
    --train_platform_type WandBPlatform \
    --batch_size 16 \
    --lr 0.0001 \
    --num_epochs 100 \
    --device 0 \
    --overwrite

echo "학습이 시작되었습니다. WandB 대시보드에서 진행상황을 확인하세요!"
echo "https://wandb.ai/your-username/motion-diffusion-model"