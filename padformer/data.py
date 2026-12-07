import json

import torch
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import Dataset

from .losses import IMAGENET_MEAN, IMAGENET_STD


def load_rgb(path):
    return Image.open(path).convert('RGB')


def test_transform(size=224):
    return T.Compose([T.Resize((size, size)), T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


class ReferenceDataset(Dataset):
    """Training samples from a metadata JSON: [{"target": path, "references": [paths], "class": str}, ...].

    within_view=True  -> stage 1: references are rotated + elastically deformed copies of the target.
    within_view=False -> stage 2: references are other anomaly-free views of the same object.
    """

    def __init__(self, metadata_path, size=224, within_view=False, rot_deg=30., elastic_alpha=50., elastic_sigma=5.):
        with open(metadata_path) as f:
            self.data = json.load(f)
        self.within_view = within_view
        self.resize = T.Resize(int(size * 256 / 224))
        self.tf = T.Compose([self.resize, T.RandomCrop(size), T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
        self.self_aug = T.Compose([T.RandomRotation(rot_deg), T.ElasticTransform(alpha=elastic_alpha, sigma=elastic_sigma)])
        print(f'Loaded {len(self.data)} samples from {metadata_path} (within_view={within_view})')

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        s = self.data[i]
        target = load_rgb(s['target'])
        if self.within_view:
            small = self.resize(target)
            refs = [self.self_aug(small) for _ in s['references']]
        else:
            refs = [load_rgb(p) for p in s['references']]
        return self.tf(target), [self.tf(r) for r in refs]
