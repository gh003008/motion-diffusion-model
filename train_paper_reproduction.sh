#!/bin/bash
# Motion Diffusion Model - 논문 조건 재현 학습

echo "=== 📚 논문 조건 재현 학습 시작 ==="
echo "Dataset: HumanML3D"
echo "Architecture: Transformer Encoder"
echo "Text Encoder: CLIP"
echo "Latent Dim: 512"
echo "Diffusion Steps: 1000"
echo "Learning Rate: 0.0001"
echo "Batch Size: 64"
echo "Expected Epochs: ~300 for good results"
echo "Expected Time: ~24-48 hours on 4x RTX A5000"
echo ""

# WandB 설정
export WANDB_PROJECT="motion-diffusion-model-reproduction"
export WANDB_NAME="humanml_trans_enc_512_reproduction"

# 학습 시작
python -m train.train_mdm \
    --save_dir ./save/reproduction_humanml_trans_enc_512 \
    --dataset humanml \
    --cond_mode text \
    --lambda_rcxyz 0.0 \
    --lambda_vel 0.0 \
    --lambda_pose 1.0 \
    --lambda_orient 1.0 \
    --lambda_loc 1.0 \
    --latent_dim 512 \
    --layers 8 \
    --diffusion_steps 1000 \
    --noise_schedule cosine \
    --predict_xstart True \
    --learn_sigma False \
    --dropout 0.0 \
    --attention_resolutions "16,8" \
    --num_heads 4 \
    --lr 0.0001 \
    --weight_decay 0.0 \
    --lr_anneal_steps 0 \
    --batch_size 64 \
    --num_epochs 500 \
    --arch trans_enc \
    --emb_trans_dec False \
    --save_interval 10000 \
    --log_interval 1000 \
    --eval_batch_size 32 \
    --eval_split test \
    --eval_rep_times 3 \
    --cond_mask_prob 0.1 \
    --train_platform_type WandBPlatform \
    --device 0

echo "✅ 학습이 완료되었습니다!"