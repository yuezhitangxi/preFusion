#!/usr/bin/env bash
set -e

# Usage: bash run.sh [GPU_ID]
# Example: bash run.sh 0

gpu_id=${1:-0}

# Datasets: dataset directory and split name
# For MMKG datasets, the split is "norm"; for DBP15K it is language pairs
datasets=(
  "FBDB15K:norm"
  "FBYG15K:norm"
  "DBP15K:zh_en"
  "DBP15K:ja_en"
  "DBP15K:fr_en"
)

# Ratios for FB-* datasets
ratios_fb=(0.8 0.5 0.2)
# Ratios for DBP15K datasets
ratios_dbp=(0.3)

# Seeds to run
seeds=(2023 2024 2025)

# Common hyperparameters
il_start=50
bsize=3500
adapter_choice=0
dropout=0.0
rank=8
use_GphForward=1
other_modal_type=0
Is_LMFSoftmax=0
joint_type=1
mr_fusion_type=7
final_fusion_type=(0)

mkdir -p logs

for item in "${datasets[@]}"; do
  IFS=":" read -r dataset split <<< "$item"

  if [[ "$dataset" == "DBP15K" ]]; then
    dataset_dir='DBP15K'
    tau=0.1
    ratios=("${ratios_dbp[@]}")
  else
    dataset_dir='mmkg'
    tau=0.1
    ratios=("${ratios_fb[@]}")
  fi

  for ratio in "${ratios[@]}"; do
    for seed in "${seeds[@]}"; do
      echo "Running dataset=${dataset}, split=${split}, ratio=${ratio}, seed=${seed}"
      current_datetime=$(date +"%Y-%m-%d-%H-%M")
      head_name=${current_datetime}_${dataset}_${split}
      file_name=${head_name}_${ratio}_seed${seed}

      CUDA_VISIBLE_DEVICES=${gpu_id} python3 -u src/run.py \
        --file_dir data/${dataset_dir}/${dataset}/${split} \
        --pred_name ${file_name} \
        --rate ${ratio} \
        --lr .0005 \
        --epochs 500 \
        --dropout ${dropout} \
        --hidden_units "300,300,300" \
        --check_point 50 \
        --bsize ${bsize} \
        --il_start ${il_start} \
        --semi_learn_step 5 \
        --csls \
        --csls_k 3 \
        --seed ${seed} \
        --tau ${tau} \
        --tau2 4.0 \
        --structure_encoder "Dualmodal-joint-LMF" \
        --joint_type ${joint_type} \
        --img_dim 300 \
        --attr_dim 300 \
        --name_dim 100 \
        --char_dim 100 \
        --bi_adapter \
        --adapter_choice ${adapter_choice} \
        --use_ms_loss \
        --use_joint_loss \
        --joint_use_nce \
        --use_cosface_loss \
        --cosface_margin 0.15 \
        --cosface_scale 2 \
        --cosface_hard_topk 10 \
        --cosface_hard_weight 0.05 \
        --cosface_hard_margin 0.15 \
        --cosface_focal_gamma 0 \
        --cosface_t_max 0.1 \
        --cosface_warmup_epoch 50 \
        --LMFrank ${rank} \
        --use_GphForward ${use_GphForward} \
        --add_other_modal ${other_modal_type} \
        --Is_LMFSoftmax ${Is_LMFSoftmax} \
        --mr_fusion_type ${mr_fusion_type} \
        --final_fusion_type ${final_fusion_type} \
        --use_proxy \
        --w_name \
        --w_char > logs/${file_name}.log 2>&1

      echo "Finished ${file_name}"
      echo "$0" >> logs/${file_name}.log
    done
  done
done
