#!/usr/bin/env python
# coding: utf-8
"""
resnet_shallow.py
==================

A shallow trained member of the CIFAR ResNet family, as an observation on the family's
accuracy--depth trade-off (experiments supplement, "A shallow trained member of the
family"). It is not a topological prediction: the collapsed depths read by the tower on
the pretrained family are 9--20 blocks.

The architecture is the standard CIFAR ResNet of the pretrained family
(chenyaofo/pytorch-cifar-models): a 3x3(3->16) stem, three stages of `n` BasicBlocks at
16/32/64 channels (the last two stages downsampling), global-average-pool, linear head.
Total = 6n+2 layers, 3n BasicBlocks. So `--n 2` is the 6-block ResNet-14, `--n 3` is
ResNet-20, etc.

    python experiments/resnet_shallow.py --n 2 --epochs 160 --workers 4    # ResNet-14
    python experiments/resnet_shallow.py --n 3                             # ResNet-20 control

Needs torch + torchvision + a CIFAR-10 download.
Reports the best test top-1 over epochs; writes
results/resnet_shallow/<tag>/{params.json,log.txt,result.json,resnet_shallow_training.png}.
"""

import os
import sys
import time
import json
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ----------------------------------------------------------------------------- model
def build_cifar_resnet(n, num_classes=10):
    """Standard CIFAR ResNet with `n` BasicBlocks per stage (total 3n blocks, 6n+2
    layers), identical in form to the pretrained family we analyse."""
    import torch.nn as nn

    class BasicBlock(nn.Module):
        def __init__(self, cin, cout, stride=1):
            super().__init__()
            self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
            self.b1 = nn.BatchNorm2d(cout)
            self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
            self.b2 = nn.BatchNorm2d(cout)
            self.short = nn.Sequential()
            if stride != 1 or cin != cout:
                self.short = nn.Sequential(
                    nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))
            self.relu = nn.ReLU(inplace=True)

        def forward(self, x):
            out = self.relu(self.b1(self.c1(x)))
            out = self.b2(self.c2(out))
            return self.relu(out + self.short(x))

    class CifarResNet(nn.Module):
        def __init__(self, n, num_classes):
            super().__init__()
            self.stem = nn.Sequential(nn.Conv2d(3, 16, 3, 1, 1, bias=False),
                                      nn.BatchNorm2d(16), nn.ReLU(inplace=True))
            def stage(cin, cout, blocks, stride):
                layers = [BasicBlock(cin, cout, stride)]
                layers += [BasicBlock(cout, cout, 1) for _ in range(blocks - 1)]
                return nn.Sequential(*layers)
            self.s1 = stage(16, 16, n, 1)
            self.s2 = stage(16, 32, n, 2)
            self.s3 = stage(32, 64, n, 2)
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.fc = nn.Linear(64, num_classes)

        def forward(self, x):
            x = self.stem(x)
            x = self.s3(self.s2(self.s1(x)))
            x = self.pool(x).flatten(1)
            return self.fc(x)

    return CifarResNet(n, num_classes)


# ----------------------------------------------------------------------------- data
def cifar10_loaders(batch=128, workers=0, pin=False,
                    root="~/.torchvision/datasets/CIFAR10"):
    import torch
    import torchvision as tv
    import torchvision.transforms as T
    mean, std = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)
    tr_tf = T.Compose([T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(),
                       T.ToTensor(), T.Normalize(mean, std)])
    te_tf = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
    tr = tv.datasets.CIFAR10(root, train=True, download=True, transform=tr_tf)
    te = tv.datasets.CIFAR10(root, train=False, download=True, transform=te_tf)
    # workers=0 avoids the macOS spawn / file-descriptor crash; pin_memory helps CUDA only
    return (torch.utils.data.DataLoader(tr, batch, shuffle=True, num_workers=workers,
                                        pin_memory=pin),
            torch.utils.data.DataLoader(te, 256, shuffle=False, num_workers=workers,
                                        pin_memory=pin))


# --------------------------------------------------------------------------- train
def train(n, epochs=160, lr=0.1, wd=5e-4, batch=128, seed=0, workers=0, outdir="."):
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        dev = "cuda"
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        dev = "mps"                                   # Apple-silicon GPU
    else:
        dev = "cpu"
    model = build_cifar_resnet(n).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    n_blocks = 3 * n
    print(f"CIFAR ResNet: n={n} -> {n_blocks} BasicBlocks ({6*n+2} layers), "
          f"{n_params/1e6:.2f}M params, device {dev}")

    tr, te = cifar10_loaders(batch, workers=workers, pin=(dev == "cuda"))
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=wd,
                          nesterov=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss()

    def evaluate():
        model.eval(); correct = total = 0
        with torch.no_grad():
            for x, y in te:
                x, y = x.to(dev), y.to(dev)
                correct += (model(x).argmax(1) == y).sum().item(); total += y.size(0)
        return 100.0 * correct / total

    best, t0, history = 0.0, time.time(), []
    for ep in range(epochs):
        model.train()
        for x, y in tr:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad(); loss = crit(model(x), y); loss.backward(); opt.step()
        sched.step()
        acc = evaluate(); best = max(best, acc)
        history.append(dict(epoch=ep, top1=round(acc, 2), best=round(best, 2)))
        if ep % 10 == 0 or ep == epochs - 1:
            print(f"  epoch {ep:3d}/{epochs}: test top-1 {acc:5.2f}  (best {best:5.2f})  "
                  f"[{time.time()-t0:.0f}s]")
    print(f"\n  BEST test top-1 = {best:.2f}%  (n={n}, {n_blocks} blocks, "
          f"{n_params/1e6:.2f}M params)")

    # training-curve figure (test top-1 vs epoch)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        e = [h["epoch"] for h in history]
        fig, ax = plt.subplots(figsize=(6.4, 4.0))
        ax.plot(e, [h["top1"] for h in history], "-", color="tab:blue", label="test top-1")
        ax.plot(e, [h["best"] for h in history], "-", color="tab:blue", alpha=0.35,
                label="best-so-far")
        ax.set_xlabel("epoch"); ax.set_ylabel("CIFAR-10 test top-1 (%)")
        ax.axhline(92.6, color="0.5", ls="--", lw=0.8); ax.axhline(94.4, color="0.5", ls=":", lw=0.8)
        ax.text(1, 92.7, "ResNet-20 (9 blocks): 92.6%", fontsize=7, color="0.4")
        ax.text(1, 94.5, "ResNet-56 (27 blocks): 94.4%", fontsize=7, color="0.4")
        ax.set_title(f"ResNet-{6*n+2} ({n_blocks} blocks) trained from scratch")
        ax.legend(fontsize=8, loc="lower right"); fig.tight_layout()
        fig.savefig(os.path.join(outdir, "resnet_shallow_training.png"), dpi=150)
        plt.close(fig)
        print(f"  saved {os.path.join(outdir, 'resnet_shallow_training.png')}")
    except Exception as ex:
        print(f"  (training-curve plot skipped: {ex})")

    return dict(n=n, n_blocks=n_blocks, n_layers=6 * n + 2, params=int(n_params),
                best_top1=best, epochs=epochs, seed=seed, history=history)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2,
                    help="BasicBlocks per stage; total blocks = 3n, layers = 6n+2. "
                         "n=2 -> 6-block ResNet-14.")
    ap.add_argument("--epochs", type=int, default=160)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=0,
                    help="dataloader workers; keep 0 on macOS (spawn/fd limits).")
    args = ap.parse_args()
    from ltep import output
    rd = output.run_dir("resnet_shallow", tag=f"n{args.n}_ep{args.epochs}")
    output.save_params(rd, dict(vars(args)))
    with output.capture(rd):
        res = train(args.n, epochs=args.epochs, lr=args.lr, seed=args.seed,
                    workers=args.workers, outdir=rd)
        with open(os.path.join(rd, "result.json"), "w") as f:
            json.dump(res, f, indent=2)
    print("saved", rd)
