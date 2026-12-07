"""Build train / test metadata JSONs for MAD-Sim, PIAD, MVTec-AD and VisA.

  python prepare_data.py --dataset mad   --root data/MAD-Sim        --num_refs 4
  python prepare_data.py --dataset piad  --root data/PIAD_dataset   --num_refs 4
  python prepare_data.py --dataset mvtec --root data/mvtec          --num_refs 2
  python prepare_data.py --dataset visa  --root data/VisA_pytorch/1cls --num_refs 2

Writes data/<dataset>-<N>-train.json and data/<dataset>-<N>-test-<strategy>.json.
Train: each anomaly-free image is a target with N randomly selected other anomaly-free views of the same object.
Test:  each test image gets N anomaly-free training references, chosen by --ref_strategy:
         random   N random training views (default for all datasets)
         nearest  the closest training view (pixel MSE) and its neighbouring views
"""
import argparse
import json
import os
import random
import re

import numpy as np
from PIL import Image
from tqdm import tqdm

IMG_EXT = ('.png', '.jpg', '.jpeg')


def natural_key(p):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)', os.path.basename(p))]


def list_images(d):
    if not os.path.isdir(d):
        return []
    return sorted([os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith(IMG_EXT)], key=natural_key)


def find_classes(dataset, root):
    """Yield (class_name, class_dir, train_dir)."""
    if dataset == 'piad':  # PIAD: {Real,Sim}/{CL,IL}/<class>; Real uses images/, Sim uses train/
        for domain in ('Real', 'Sim'):
            for group in ('CL', 'IL'):
                gdir = os.path.join(root, domain, group)
                for c in sorted(os.listdir(gdir)) if os.path.isdir(gdir) else []:
                    cdir = os.path.join(gdir, c)
                    train = next((os.path.join(cdir, t) for t in ('train/good', 'train', 'images')
                                  if list_images(os.path.join(cdir, t))), None)
                    if train:
                        yield f'{domain}_{group}_{c}', cdir, train
    else:  # MVTec-style: <class>/train/good, <class>/test/<defect>, <class>/ground_truth/<defect>
        for c in sorted(os.listdir(root)):
            cdir = os.path.join(root, c)
            if os.path.isdir(os.path.join(cdir, 'train', 'good')):
                yield c, cdir, os.path.join(cdir, 'train', 'good')


def find_mask(cdir, defect, img_path):
    stem = os.path.splitext(os.path.basename(img_path))[0]
    for name in (f'{stem}_mask.png', f'{stem}.png'):
        p = os.path.join(cdir, 'ground_truth', defect, name)
        if os.path.exists(p):
            return p
    return ''


def load_small(p, size=224):
    return np.asarray(Image.open(p).convert('RGB').resize((size, size)), dtype=np.float32)


def window(n_total, center, n):
    start = min(max(0, center - (n - 1) // 2), max(0, n_total - n))
    return list(range(start, min(n_total, start + n)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, choices=['mad', 'piad', 'mvtec', 'visa'])
    ap.add_argument('--root', required=True)
    ap.add_argument('--num_refs', type=int, default=4)
    ap.add_argument('--out_dir', default='data')
    ap.add_argument('--ref_strategy', choices=['random', 'nearest'], default='random',
                    help='how test references are chosen (training references are always random)')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    strategy = args.ref_strategy
    rng = random.Random(args.seed)
    N = args.num_refs
    train, test = [], []

    for cls, cdir, tdir in find_classes(args.dataset, args.root):
        imgs = list_images(tdir)
        # --- train: every anomaly-free image is a target with N other random views of the same object
        for i, p in enumerate(imgs):
            others = imgs[:i] + imgs[i + 1:]
            train.append({'target': p, 'references': rng.sample(others, min(N, len(others))), 'class': cls})
        # --- test
        tests = [(d, p) for d in sorted(os.listdir(os.path.join(cdir, 'test')))
                 for p in list_images(os.path.join(cdir, 'test', d))]
        feats = np.stack([load_small(p) for p in imgs]) if strategy == 'nearest' else None
        for defect, p in tqdm(tests, desc=cls):
            if strategy == 'nearest':
                best = int(((feats - load_small(p)[None]) ** 2).mean(axis=(1, 2, 3)).argmin())
                refs = [imgs[i] for i in window(len(imgs), best, N)]
            else:
                refs = rng.sample(imgs, min(N, len(imgs)))
            is_good = defect.startswith('good')  # PIAD-Sim also has good_1 / good_2
            test.append({'target': p, 'references': refs, 'class': cls, 'label': int(not is_good),
                         'mask': '' if is_good else find_mask(cdir, defect, p)})
        print(f'{cls}: {len(imgs)} train views, {len(tests)} test images')

    os.makedirs(args.out_dir, exist_ok=True)
    for split, data in (('train', train), (f'test-{strategy}', test)):
        out = os.path.join(args.out_dir, f'{args.dataset}-{N}-{split}.json')
        with open(out, 'w') as f:
            json.dump(data, f, indent=1)
        print(f'Wrote {len(data)} entries to {out}')


if __name__ == '__main__':
    main()
