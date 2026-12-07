#!/usr/bin/env bash
# Download datasets / weights into ./data and ./weights.
#   bash scripts/download.sh weights      # MAE ViT-L encoder + VGG-19 (perceptual loss)
#   bash scripts/download.sh mad          # MAD-Sim   (PAD, Zhou et al. NeurIPS'23)
#   bash scripts/download.sh piad         # PIAD      (Yang et al.)
#   bash scripts/download.sh visa         # VisA      (converted to the 1cls layout)
#   bash scripts/download.sh mvtec        # MVTec-AD  (manual download, see below)
#   bash scripts/download.sh all
set -e
cd "$(dirname "$0")/.."
mkdir -p data weights

weights() {
  wget -nc -P weights https://dl.fbaipublicfiles.com/mae/pretrain/mae_pretrain_vit_large.pth
  wget -nc -P weights https://www.vlfeat.org/matconvnet/models/imagenet-vgg-verydeep-19.mat
}

# Extract a Google-Drive archive and move the folder that contains $3 to data/$2
gdrive() {
  local id=$1 name=$2 marker=$3 tmp=data/_tmp_$2
  [ -d "data/$name" ] && { echo "data/$name exists, skipping"; return; }
  mkdir -p "$tmp"
  gdown "$id" -O "$tmp/archive"
  (cd "$tmp" && (unzip -q archive || tar -xf archive)) && rm "$tmp/archive"
  local dir; dir=$(dirname "$(find "$tmp" -type d -name "$marker" | head -n1)")
  mv "$dir" "data/$name" && rm -rf "$tmp"
}

mad()  { gdrive 1XlW5v_PCXMH49RSKICkskKjd2A5YDMQq MAD-Sim 01Gorilla; }
piad() { gdrive 13UjRuIQqg_gVAXxJf4T8PIj_QeJ204rD PIAD_dataset Real; }

visa() {
  [ -d data/VisA_pytorch/1cls ] && { echo "data/VisA_pytorch exists, skipping"; return; }
  wget -nc -P data https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar
  mkdir -p data/VisA && tar -xf data/VisA_20220922.tar -C data/VisA
  wget -q -O data/visa_prepare.py https://raw.githubusercontent.com/amazon-science/spot-diff/main/utils/prepare_data.py
  wget -q -O data/visa_1cls.csv  https://raw.githubusercontent.com/amazon-science/spot-diff/main/split_csv/1cls.csv
  python data/visa_prepare.py --split-type 1cls --data-folder data/VisA --save-folder data/VisA_pytorch --split-file data/visa_1cls.csv
  rm -rf data/VisA data/VisA_20220922.tar data/visa_prepare.py data/visa_1cls.csv
}

mvtec() {
  [ -d data/mvtec/bottle ] && { echo "data/mvtec exists"; return; }
  echo "MVTec-AD requires accepting its license: download mvtec_anomaly_detection.tar.xz from"
  echo "  https://www.mvtec.com/company/research/datasets/mvtec-ad/downloads"
  echo "then run:  mkdir -p data/mvtec && tar -xf mvtec_anomaly_detection.tar.xz -C data/mvtec"
}

case "$1" in
  weights|mad|piad|visa|mvtec) "$1" ;;
  all) weights; mad; piad; visa; mvtec ;;
  *) echo "usage: $0 {weights|mad|piad|visa|mvtec|all}"; exit 1 ;;
esac
