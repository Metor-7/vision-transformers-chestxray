import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from config import CACHE_FILE, IMG_SIZE, INDEX_FILE, LABELS

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def load_index():
    return pd.read_csv(INDEX_FILE)


def open_images():
    n = len(load_index())
    return np.memmap(CACHE_FILE, dtype=np.uint8, mode="r", shape=(n, IMG_SIZE, IMG_SIZE))


def to_tensor(batch_u8, size=IMG_SIZE):
    """uint8 (B,H,W) array -> ImageNet-normalised float (B,3,size,size)."""
    x = torch.from_numpy(np.array(batch_u8)).float().div_(255).unsqueeze(1)
    if size != x.shape[-1]:
        x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False, antialias=True)
    return (x.expand(-1, 3, -1, -1) - MEAN) / STD


class ChestXray(Dataset):
    """Images from the uint8 cache; light augmentation when train=True."""

    def __init__(self, rows, size=IMG_SIZE, train=False):
        self.images = None  # opened lazily so DataLoader workers don't pickle the memmap
        self.rows = np.asarray(rows)
        self.y = load_index()[LABELS].values.astype(np.float32)
        self.size, self.train = size, train

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        if self.images is None:
            self.images = open_images()
        r = self.rows[i]
        x = to_tensor(self.images[r][None], self.size)[0]
        if self.train:
            if torch.rand(1) < 0.5:
                x = x.flip(-1)
            angle = float(torch.empty(1).uniform_(-10, 10))
            scale = float(torch.empty(1).uniform_(0.9, 1.1))
            theta = torch.tensor(np.deg2rad(angle))
            mat = torch.tensor([[torch.cos(theta) / scale, -torch.sin(theta) / scale, float(torch.empty(1).uniform_(-.05, .05))],
                                [torch.sin(theta) / scale, torch.cos(theta) / scale, float(torch.empty(1).uniform_(-.05, .05))]],
                               dtype=torch.float32)[None]
            grid = F.affine_grid(mat, (1, 3, self.size, self.size), align_corners=False)
            x = F.grid_sample(x[None], grid, padding_mode="border", align_corners=False)[0]
        return x, torch.from_numpy(self.y[r])
