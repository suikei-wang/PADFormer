import scipy.io
import torch
import torch.nn as nn
from torchvision.models import vgg19

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class PerceptualLoss(nn.Module):
    """VGG-19 perceptual loss (Chen & Koltun style) with MatConvNet ImageNet weights.
    Expects RGB images in [0, 1]."""

    LAYERS = [0, 2, 5, 7, 10, 12, 14, 16, 19, 21, 23, 25, 28, 30, 32, 34]
    BLOCKS = [0, 4, 9, 14, 23, 32]
    SCALES = [1., 1 / 2.6, 1 / 4.8, 1 / 3.7, 1 / 5.6, 10 / 1.5]

    def __init__(self, vgg_mat_path):
        super().__init__()
        vgg = vgg19()
        for i, layer in enumerate(vgg.features):
            if isinstance(layer, nn.MaxPool2d):
                vgg.features[i] = nn.AvgPool2d(2, 2)
        layers = scipy.io.loadmat(vgg_mat_path)['layers'][0]
        with torch.no_grad():
            for idx in self.LAYERS:
                w, b = layers[idx][0][0][2][0]
                vgg.features[idx].weight.copy_(torch.from_numpy(w).permute(3, 2, 0, 1))
                vgg.features[idx].bias.copy_(torch.from_numpy(b).view(-1))
        self.blocks = nn.ModuleList([vgg.features[a:b] for a, b in zip(self.BLOCKS[:-1], self.BLOCKS[1:])]).eval()
        self.register_buffer('mean', torch.tensor([123.68, 116.779, 103.939]).view(1, 3, 1, 1))
        self.requires_grad_(False)

    def forward(self, pred, target):
        x, y = pred * 255. - self.mean, target * 255. - self.mean
        loss = self.SCALES[0] * (x - y).abs().mean()
        for blk, s in zip(self.blocks, self.SCALES[1:]):
            x, y = blk(x), blk(y)
            loss = loss + s * (x - y).abs().mean()
        return loss / 255.


class ReconstructionLoss(nn.Module):
    def __init__(self, vgg_mat_path=None, perceptual_weight=0.5):
        super().__init__()
        self.perceptual = PerceptualLoss(vgg_mat_path) if vgg_mat_path and perceptual_weight > 0 else None
        self.w = perceptual_weight
        self.register_buffer('m', torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer('s', torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, model, imgs, pred, mask):
        target = model.patchify(imgs)
        mse = ((pred - target) ** 2).mean(-1)
        loss = (mse * mask).sum() / mask.sum()             # MSE on masked patches
        if self.perceptual is not None:
            to01 = lambda x: (x.float() * self.s + self.m).clamp(0, 1)
            loss = loss + self.w * self.perceptual(to01(model.unpatchify(pred)), to01(imgs))
        return loss
