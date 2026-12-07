"""PADFormer training.

Stage 1 (within-view):  python train.py --stage within --train_json data/mad-4-train.json --init weights/mae_pretrain_vit_large.pth --epochs 50
Stage 2 (cross-view):   python train.py --stage cross  --train_json data/mad-4-train.json --init output/mad-4-within/checkpoint-last.pth --epochs 250
Multi-GPU: torchrun --nproc_per_node=4 train.py ...
"""
import argparse
import json
import math
import os
import time

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler, RandomSampler

from padformer.data import ReferenceDataset
from padformer.losses import ReconstructionLoss
from padformer.model import MODELS, load_checkpoint


def get_args():
    p = argparse.ArgumentParser('PADFormer training')
    p.add_argument('--train_json', required=True)
    p.add_argument('--stage', choices=['within', 'cross'], default='cross')
    p.add_argument('--model', choices=list(MODELS), default='large')
    p.add_argument('--init', default='', help='MAE-pretrained weights (stage 1) or stage-1 checkpoint (stage 2)')
    p.add_argument('--resume', default='', help='resume from a checkpoint of this run (model + optimizer)')
    p.add_argument('--output_dir', default='')
    p.add_argument('--epochs', type=int, default=250)
    p.add_argument('--batch_size', type=int, default=4, help='per GPU')
    p.add_argument('--accum_iter', type=int, default=1)
    p.add_argument('--lr', type=float, default=4e-4, help='peak learning rate')
    p.add_argument('--min_lr', type=float, default=0.)
    p.add_argument('--warmup_steps', type=int, default=2500)
    p.add_argument('--weight_decay', type=float, default=0.05)
    p.add_argument('--mask_ratio', type=float, default=0.4)
    p.add_argument('--rot_deg', type=float, default=30., help='within-view: max random rotation (degrees)')
    p.add_argument('--elastic_alpha', type=float, default=50., help='within-view: elastic deformation magnitude')
    p.add_argument('--elastic_sigma', type=float, default=5., help='within-view: elastic deformation smoothness')
    p.add_argument('--perceptual_weight', type=float, default=0.5, help='lambda in Eq. (4); 0 = MSE only')
    p.add_argument('--vgg_path', default='weights/imagenet-vgg-verydeep-19.mat')
    p.add_argument('--amp', type=int, default=1)
    p.add_argument('--num_workers', type=int, default=8)
    p.add_argument('--save_freq', type=int, default=50, help='keep checkpoint-<epoch>.pth every N epochs')
    p.add_argument('--seed', type=int, default=0)
    return p.parse_args()


def setup_distributed():
    if 'RANK' not in os.environ:
        return 0, 1, torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dist.init_process_group('nccl')
    local_rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local_rank)
    return dist.get_rank(), dist.get_world_size(), torch.device('cuda', local_rank)


def lr_at(step, total, args):
    if step < args.warmup_steps:
        return args.lr * step / args.warmup_steps
    t = (step - args.warmup_steps) / max(1, total - args.warmup_steps)
    return args.min_lr + (args.lr - args.min_lr) * 0.5 * (1 + math.cos(math.pi * min(t, 1.0)))


def main():
    args = get_args()
    rank, world, device = setup_distributed()
    is_main = rank == 0
    if not args.output_dir:
        args.output_dir = os.path.join('output', f'{os.path.basename(args.train_json).replace("-train.json", "")}-{args.stage}')
    os.makedirs(args.output_dir, exist_ok=True)
    torch.manual_seed(args.seed + rank)

    dataset = ReferenceDataset(args.train_json, within_view=args.stage == 'within', rot_deg=args.rot_deg,
                               elastic_alpha=args.elastic_alpha, elastic_sigma=args.elastic_sigma)
    sampler = DistributedSampler(dataset, shuffle=True) if world > 1 else RandomSampler(dataset)
    loader = DataLoader(dataset, sampler=sampler, batch_size=args.batch_size, num_workers=args.num_workers,
                        pin_memory=True, drop_last=True)

    model = MODELS[args.model]()
    if args.init:
        load_checkpoint(model, args.init)
    model.to(device)
    criterion = ReconstructionLoss(args.vgg_path if args.perceptual_weight > 0 else None,
                                   args.perceptual_weight).to(device)
    ddp = torch.nn.parallel.DistributedDataParallel(model, device_ids=[device.index], find_unused_parameters=True) \
        if world > 1 else model

    decay = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim > 1]
    no_decay = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim <= 1]
    optimizer = torch.optim.AdamW([{'params': decay, 'weight_decay': args.weight_decay},
                                   {'params': no_decay, 'weight_decay': 0.}], lr=args.lr, betas=(0.9, 0.95))
    scaler = torch.cuda.amp.GradScaler(enabled=bool(args.amp))

    start_epoch = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location='cpu', weights_only=False)
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        scaler.load_state_dict(ckpt['scaler'])
        start_epoch = ckpt['epoch'] + 1

    steps_per_epoch = len(loader) // args.accum_iter
    total_steps = steps_per_epoch * args.epochs
    if is_main:
        print(f'{args.stage}-view training | {len(dataset)} samples | world={world} | {total_steps} optimizer steps')

    for epoch in range(start_epoch, args.epochs):
        if world > 1:
            sampler.set_epoch(epoch)
        ddp.train()
        t0, running = time.time(), 0.
        optimizer.zero_grad()
        for it, (img, refs) in enumerate(loader):
            step = epoch * steps_per_epoch + it // args.accum_iter
            for g in optimizer.param_groups:
                g['lr'] = lr_at(step, total_steps, args)
            img = img.to(device, non_blocking=True)
            refs = [r.to(device, non_blocking=True) for r in refs]
            with torch.autocast(device.type, enabled=bool(args.amp)):
                pred, mask = ddp(img, refs, mask_ratio=args.mask_ratio)
                loss = criterion(model, img, pred, mask)
            if not math.isfinite(loss.item()):
                raise RuntimeError(f'Loss is {loss.item()}, stopping')
            scaler.scale(loss / args.accum_iter).backward()
            if (it + 1) % args.accum_iter == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
            running += loss.item()
            if is_main and it % 50 == 0:
                print(f'epoch {epoch} [{it}/{len(loader)}] loss {loss.item():.4f} lr {optimizer.param_groups[0]["lr"]:.2e}')

        if is_main:
            stats = {'epoch': epoch, 'loss': running / len(loader), 'time': time.time() - t0}
            print(stats)
            with open(os.path.join(args.output_dir, 'log.txt'), 'a') as f:
                f.write(json.dumps(stats) + '\n')
            ckpt = {'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'scaler': scaler.state_dict(),
                    'epoch': epoch, 'args': vars(args)}
            torch.save(ckpt, os.path.join(args.output_dir, 'checkpoint-last.pth'))
            if (epoch + 1) % args.save_freq == 0 or epoch + 1 == args.epochs:
                torch.save({'model': model.state_dict(), 'epoch': epoch, 'args': vars(args)},
                           os.path.join(args.output_dir, f'checkpoint-{epoch}.pth'))
    if world > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
