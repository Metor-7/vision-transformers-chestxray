"""Run a frozen ImageNet/self-supervised backbone over every cached image and save
multi-scale pooled features (avg + max pooling of several stages) as float16.

Resumable: progress is written to the output memmap in chunks and recorded in a
.progress file, so an interrupted run continues where it stopped.

usage: python src/extract_features.py {densenet121|mobilenetv2|vit}
"""
import sys
import time

import numpy as np
import timm
import torch

from config import CACHE_DIR
from data import open_images, to_tensor

BACKBONES = {
    "densenet121": "densenet121.tv_in1k",
    "mobilenetv2": "mobilenetv2_100.ra_in1k",
    "vit": "vit_small_patch14_dinov2.lvd142m",
}


def build(key):
    name = BACKBONES[key]
    if key == "vit":
        model = timm.create_model(name, pretrained=True, num_classes=0, img_size=224)

        def fn(x):
            feats = []
            for patch, cls in model.get_intermediate_layers(x, n=4, return_prefix_tokens=True, norm=True):
                feats += [cls[:, 0], patch.mean(1), patch.amax(1)]
            return torch.cat(feats, 1)
    else:
        idx = (2, 3, 4) if key == "densenet121" else (1, 2, 3, 4)
        model = timm.create_model(name, pretrained=True, features_only=True, out_indices=idx)
        model = model.to(memory_format=torch.channels_last)

        def fn(x):
            maps = model(x.contiguous(memory_format=torch.channels_last))
            return torch.cat([torch.cat([m.mean((2, 3)), m.amax((2, 3))], 1) for m in maps], 1)

    model.eval()
    return fn


@torch.inference_mode()
def main(key, batch=64, chunk=2048):
    torch.set_num_threads(torch.get_num_threads())
    fn = build(key)
    images = open_images()
    n = len(images)
    dim = fn(to_tensor(images[:2])).shape[1]
    out_path, prog_path = CACHE_DIR / f"feat_{key}.f16", CACHE_DIR / f"feat_{key}.progress"
    done = int(prog_path.read_text()) if prog_path.exists() else 0
    out = np.memmap(out_path, dtype=np.float16, mode="r+" if done else "w+", shape=(n, dim))
    print(f"{key}: dim={dim}, resuming at {done}/{n}", flush=True)

    t0, start = time.time(), done
    while done < n:
        end = min(done + chunk, n)
        for s in range(done, end, batch):
            e = min(s + batch, end)
            out[s:e] = fn(to_tensor(images[s:e])).numpy().astype(np.float16)
        out.flush()
        prog_path.write_text(str(end))
        done = end
        rate = (done - start) / (time.time() - t0)
        print(f"{key}: {done}/{n}  {rate:.1f} img/s  eta {(n - done) / rate / 60:.0f} min", flush=True)
    (CACHE_DIR / f"feat_{key}.dim").write_text(str(dim))
    print(f"{key}: finished", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
