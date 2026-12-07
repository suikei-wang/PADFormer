"""PADFormer inference + evaluation.

  python evaluate.py --checkpoint output/mad-4-cross/checkpoint-249.pth --test_json data/mad-4-test.json

For each query: I=15 reconstructions with random masks (r=0.4); per pass, the squared CIELAB error between the
Gaussian-filtered query (sigma=1.4, 7x7) and the reconstruction; the mean error is kept only where the
across-pass variance exceeds its median. Image score = max of the map.
Reports per-class and mean image-AUROC, pixel-AUROC and AUPRO.
"""
import argparse
import json
import os
from collections import defaultdict

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter
from skimage import color, measure
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

from padformer.data import load_rgb, test_transform
from padformer.losses import IMAGENET_MEAN, IMAGENET_STD
from padformer.model import MODELS, load_checkpoint


@torch.inference_mode()
def anomaly_map(model, target, refs, num_passes=15, mask_ratio=0.4, sigma=1.4, ksize=7):
    """target: [1,3,H,W]; refs: list of [1,3,H,W]. Returns (score_map [H,W], mean reconstruction [H,W,3])."""
    tgt = target.expand(num_passes, -1, -1, -1)
    pred, mask = model(tgt, [r.expand(num_passes, -1, -1, -1) for r in refs], mask_ratio=mask_ratio)
    patches = model.patchify(tgt).clone()
    m = mask.bool()
    patches[m] = pred[m].to(patches.dtype)
    mean = torch.tensor(IMAGENET_MEAN, device=target.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=target.device).view(1, 3, 1, 1)
    to_np = lambda x: (x * std + mean).clamp(0, 1).permute(0, 2, 3, 1).float().cpu().numpy()
    recon, query = to_np(model.unpatchify(patches)), to_np(target)[0]

    q_lab = color.rgb2lab(query)
    q_lab = np.stack([gaussian_filter(q_lab[..., c], sigma, truncate=(ksize // 2) / sigma) for c in range(3)], -1)
    errs = np.stack([((q_lab - color.rgb2lab(r)) ** 2).sum(-1) for r in recon])   # E_i, [I,H,W]
    var = errs.var(0)
    score = errs.mean(0) * (var > np.percentile(var, 50))
    return score, recon.mean(0)


def aupro(masks, amaps, max_fpr=0.3, num_th=200):
    """Area under the per-region-overlap curve up to max_fpr, normalised to [0, 1]."""
    region_scores = [np.sort(a[r.coords[:, 0], r.coords[:, 1]])
                     for m, a in zip(masks, amaps) for r in measure.regionprops(measure.label(m))]
    if not region_scores:
        return float('nan')
    flat = amaps.ravel()
    neg = np.sort(flat[~masks.ravel()])
    ths = np.linspace(flat.max(), flat.min(), num_th)
    fpr = 1 - np.searchsorted(neg, ths, side='right') / len(neg)
    pro = np.mean([1 - np.searchsorted(s, ths, side='right') / len(s) for s in region_scores], axis=0)
    keep = fpr <= max_fpr
    fpr, pro = np.append(fpr[keep], max_fpr), np.append(pro[keep], np.interp(max_fpr, fpr, pro))
    trapz = getattr(np, 'trapezoid', None) or np.trapz
    return float(trapz(pro, fpr) / max_fpr)


def save_vis(path, query, recon, score, gt):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 4, figsize=(12, 3))
    for a, im, t in zip(ax, [query, recon, score, gt], ['query', 'reconstruction', 'anomaly map', 'ground truth']):
        a.imshow(im, cmap='jet' if t == 'anomaly map' else 'gray')
        a.set_title(t)
        a.axis('off')
    plt.tight_layout()
    plt.savefig(path, dpi=100)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--test_json', required=True)
    ap.add_argument('--model', choices=list(MODELS), default='large')
    ap.add_argument('--num_passes', type=int, default=15)
    ap.add_argument('--mask_ratio', type=float, default=0.4)
    ap.add_argument('--classes', nargs='*', default=None, help='evaluate only these classes')
    ap.add_argument('--output_dir', default='results')
    ap.add_argument('--save_vis', action='store_true', help='save a visualization per test image')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_checkpoint(MODELS[args.model](), args.checkpoint).to(device).eval()
    tf = test_transform()

    with open(args.test_json) as f:
        entries = json.load(f)
    by_class = defaultdict(list)
    for e in entries:
        if args.classes is None or e['class'] in args.classes:
            by_class[e['class']].append(e)

    os.makedirs(args.output_dir, exist_ok=True)
    results = {}
    for cls, items in by_class.items():
        labels, scores, gts, maps = [], [], [], []
        for e in tqdm(items, desc=cls):
            target = tf(load_rgb(e['target'])).unsqueeze(0).to(device)
            refs = [tf(load_rgb(p)).unsqueeze(0).to(device) for p in e['references']]
            amap, recon = anomaly_map(model, target, refs, args.num_passes, args.mask_ratio)
            H, W = amap.shape
            gt = np.zeros((H, W), bool)
            if e['label'] and e.get('mask'):
                gt = np.asarray(Image.open(e['mask']).convert('L').resize((W, H), Image.NEAREST)) > 127
            labels.append(e['label'])
            scores.append(amap.max())
            gts.append(gt)
            maps.append(amap.astype(np.float32))
            if args.save_vis:
                d = os.path.join(args.output_dir, 'vis', cls)
                os.makedirs(d, exist_ok=True)
                name = '_'.join(e['target'].split(os.sep)[-2:]).rsplit('.', 1)[0]
                query = np.asarray(load_rgb(e['target']).resize((W, H)))
                save_vis(os.path.join(d, name + '.png'), query, recon, amap, gt)

        gts_a, maps_a = np.stack(gts), np.stack(maps)
        r = {'image_auroc': roc_auc_score(labels, scores) if len(set(labels)) > 1 else float('nan'),
             'pixel_auroc': roc_auc_score(gts_a.ravel(), maps_a.ravel()) if gts_a.any() else float('nan'),
             'aupro': aupro(gts_a, maps_a)}
        results[cls] = r
        print(f'{cls}: ' + ', '.join(f'{k}={100 * v:.1f}' for k, v in r.items()))

    mean = {k: float(np.nanmean([r[k] for r in results.values()])) for k in ('image_auroc', 'pixel_auroc', 'aupro')}
    results['mean'] = mean
    print('MEAN: ' + ', '.join(f'{k}={100 * v:.1f}' for k, v in mean.items()))
    with open(os.path.join(args.output_dir, 'metrics.json'), 'w') as f:
        json.dump(results, f, indent=2)


if __name__ == '__main__':
    main()
