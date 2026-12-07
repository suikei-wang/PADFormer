#!/usr/bin/env bash
# Full pipeline for one dataset / shot setting: data lists -> within-view -> cross-view -> evaluation.
#   bash scripts/run.sh <mad|piad|mvtec|visa> <num_refs> [num_gpus] [test_ref_strategy: random|nearest]
# e.g. bash scripts/run.sh mad 4 4
set -e
cd "$(dirname "$0")/.."
DS=$1; N=$2; GPUS=${3:-1}; STRATEGY=${4:-random}
declare -A ROOT=([mad]=data/MAD-Sim [piad]=data/PIAD_dataset [mvtec]=data/mvtec [visa]=data/VisA_pytorch/1cls)
RUN="torchrun --nproc_per_node=$GPUS"
OUT=output/$DS-$N

python prepare_data.py --dataset "$DS" --root "${ROOT[$DS]}" --num_refs "$N" --ref_strategy "$STRATEGY"

# Stage 1: within-view (self-augmented references), initialised from MAE ViT-L
$RUN train.py --stage within --train_json data/$DS-$N-train.json \
    --init weights/mae_pretrain_vit_large.pth --epochs 50 --output_dir $OUT-within

# Stage 2: cross-view (other views of the same object), initialised from stage 1
$RUN train.py --stage cross --train_json data/$DS-$N-train.json \
    --init $OUT-within/checkpoint-last.pth --epochs 250 --output_dir $OUT-cross

python evaluate.py --checkpoint $OUT-cross/checkpoint-249.pth \
    --test_json data/$DS-$N-test-$STRATEGY.json --output_dir results/$DS-$N-$STRATEGY
