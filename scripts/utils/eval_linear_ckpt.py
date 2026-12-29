"""Top-1/top-5 accuracy of a main_linear.py checkpoint on the CIFAR-100 test set.

Usage: python scripts/utils/eval_linear_ckpt.py <linear.ckpt> [data_dir]
Prints one JSON line: {"ckpt": ..., "top1": ..., "top5": ..., "n": 10000}
"""

import json
import sys

import torch
import torch.nn as nn
import torchvision
from torchvision import transforms

from solo.methods.base import BaseMethod


def main(ckpt_path: str, data_dir: str = "./datasets") -> None:
    backbone = BaseMethod._BACKBONES["resnet50"](method="taxcl")
    backbone.fc = nn.Identity()
    # CIFAR stem, identical to BaseMethod / main_linear.py
    backbone.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=2, bias=False)
    backbone.maxpool = nn.Identity()
    classifier = nn.Linear(2048, 100)

    state = torch.load(ckpt_path, map_location="cpu")["state_dict"]
    bb = {k[len("backbone."):]: v for k, v in state.items() if k.startswith("backbone.")}
    cl = {k[len("classifier."):]: v for k, v in state.items() if k.startswith("classifier.")}
    backbone.load_state_dict(bb, strict=True)
    classifier.load_state_dict(cl, strict=True)
    model = nn.Sequential(backbone, classifier).cuda().eval()

    # Same validation transform main_linear.py uses for cifar100 (solo-learn cifar_pipeline T_val).
    t_val = transforms.Compose(
        [
            transforms.Resize(size=32),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261)),
        ]
    )
    test = torchvision.datasets.CIFAR100(data_dir, train=False, download=False, transform=t_val)
    loader = torch.utils.data.DataLoader(test, batch_size=500, num_workers=8)

    correct1 = correct5 = n = 0
    with torch.no_grad():
        for x, y in loader:
            logits = model(x.cuda(non_blocking=True)).float()
            top5 = logits.topk(5, dim=1).indices.cpu()
            correct1 += (top5[:, 0] == y).sum().item()
            correct5 += (top5 == y[:, None]).any(1).sum().item()
            n += y.numel()
    print(json.dumps({"ckpt": ckpt_path, "top1": 100 * correct1 / n, "top5": 100 * correct5 / n, "n": n}))


if __name__ == "__main__":
    main(*sys.argv[1:])
