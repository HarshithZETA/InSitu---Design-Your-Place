"""
cifar_objects.py — household-object classifier trained on CIFAR-100.

WHAT THIS IS (and is not)
  CIFAR-100 is an image-CLASSIFICATION dataset of 32x32 crops, not an object-
  detection dataset. So "object detection" in In Situ is two-stage:
      1. region proposals  = connected components of the room that are neither
         wall nor floor (from the SegFormer masks)          -> object_graph.py
      2. classification    = this CNN, on each proposal crop
  The wall/floor *placement* of each object comes from pixel geometry, not from
  CIFAR. Say exactly this in the paper.

CLASSES (11): the 10 CIFAR-100 household classes + "other" (a balanced sample of
the remaining 90 classes, so the network can REJECT proposals that are not
household objects — e.g. a window or a patch of shadow).
    furniture : bed, chair, couch, table, wardrobe
    electrical: clock, lamp, television, telephone, keyboard

USAGE
    python cifar_objects.py --epochs 40            # downloads CIFAR-100 (~160 MB) once
    python cifar_objects.py --epochs 2 --fake      # offline smoke test, random data
Outputs: models/cifar_household.pt, outputs/cifar/{cifar_report.json,
         confusion_matrix.png, per_class_f1.png, training_curves.png}
"""
import argparse
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as cfg

HOUSEHOLD = ["bed", "chair", "couch", "table", "wardrobe",
             "clock", "lamp", "television", "telephone", "keyboard"]
CLASSES = HOUSEHOLD + ["other"]
OTHER = len(HOUSEHOLD)
MODEL_PATH = os.path.join(cfg.MODEL_DIR, "cifar_household.pt")
MEAN = np.array([0.507, 0.487, 0.441], np.float32)
STD = np.array([0.267, 0.256, 0.276], np.float32)


def build_net():
    import torch.nn as nn

    def block(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                             nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                             nn.MaxPool2d(2))
    return nn.Sequential(block(3, 48), block(48, 96), block(96, 192), nn.AdaptiveAvgPool2d(1),
                         nn.Flatten(), nn.Dropout(0.3), nn.Linear(192, len(CLASSES)))


def load_data(fake=False, other_train=2500, other_test=1000, seed=0):
    """Returns (xtr, ytr, xte, yte) uint8 NHWC arrays, labels in CLASSES order."""
    rng = np.random.default_rng(seed)
    if fake:
        def mk(n):
            y = rng.integers(0, len(CLASSES), n)
            x = (rng.random((n, 32, 32, 3)) * 80).astype(np.uint8)
            x += (y[:, None, None, None] * 15).astype(np.uint8)   # trivially separable
            return x, y
        return (*mk(1200), *mk(300))
    import torchvision
    root = os.path.join(cfg.BASE_DIR, "data", "cifar")
    tr = torchvision.datasets.CIFAR100(root, train=True, download=True)
    te = torchvision.datasets.CIFAR100(root, train=False, download=True)
    names = tr.classes
    missing = [h for h in HOUSEHOLD if h not in names]
    assert not missing, missing
    lut = {names.index(h): i for i, h in enumerate(HOUSEHOLD)}

    def split(ds, n_other):
        x, t = np.asarray(ds.data), np.asarray(ds.targets)
        keep = np.isin(t, list(lut))
        xs, ys = x[keep], np.array([lut[v] for v in t[keep]])
        oi = np.where(~keep)[0]
        oi = rng.choice(oi, n_other, replace=False)
        return np.concatenate([xs, x[oi]]), np.concatenate([ys, np.full(n_other, OTHER)])
    return (*split(tr, other_train), *split(te, other_test))


def preprocess(batch_u8):
    import torch
    x = (batch_u8.astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(x).permute(0, 3, 1, 2).contiguous()


def augment(xb):
    """random flip + 4px-padded random crop, on a uint8 NHWC batch."""
    out = xb.copy()
    flip = np.random.rand(len(out)) < 0.5
    out[flip] = out[flip][:, :, ::-1]
    pad = np.pad(out, ((0, 0), (4, 4), (4, 4), (0, 0)), mode="reflect")
    for i in range(len(out)):
        dy, dx = np.random.randint(0, 9, 2)
        out[i] = pad[i, dy:dy + 32, dx:dx + 32]
    return out


def predict(net, x_u8, bs=256):
    import torch
    net.eval(); outs = []
    with torch.no_grad():
        for i in range(0, len(x_u8), bs):
            outs.append(torch.softmax(net(preprocess(x_u8[i:i + bs])), 1).numpy())
    return np.concatenate(outs)


def load_classifier(path=MODEL_PATH):
    """Used by object_graph.py. Returns None if the model hasn't been trained."""
    import torch
    if not os.path.exists(path):
        return None
    net = build_net()
    net.load_state_dict(torch.load(path, map_location="cpu"))
    return net.eval()


def main(a):
    import torch
    import torch.nn as nn
    torch.set_num_threads(max(1, os.cpu_count() or 2))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    xtr, ytr, xte, yte = load_data(a.fake)
    print(f"train {len(xtr)}  test {len(xte)}  device {dev}  classes {CLASSES}")
    net = build_net().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=5e-4)
    steps = a.epochs * int(np.ceil(len(xtr) / a.bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=4e-3, total_steps=steps)
    cw = torch.tensor(len(ytr) / (len(CLASSES) * np.maximum(np.bincount(ytr, minlength=len(CLASSES)), 1)),
                      dtype=torch.float32).to(dev)
    lossf = nn.CrossEntropyLoss(weight=cw, label_smoothing=0.05)
    hist = []
    for ep in range(a.epochs):
        net.train(); perm = np.random.permutation(len(xtr)); tl = 0
        for i in range(0, len(perm), a.bs):
            idx = perm[i:i + a.bs]
            xb = preprocess(augment(xtr[idx])).to(dev); yb = torch.from_numpy(ytr[idx]).to(dev)
            opt.zero_grad(); loss = lossf(net(xb), yb); loss.backward(); opt.step(); sched.step()
            tl += loss.item() * len(idx)
        net.cpu(); acc = float((predict(net, xte).argmax(1) == yte).mean()); net.to(dev)
        hist.append(dict(epoch=ep + 1, train_loss=tl / len(xtr), test_acc=acc))
        print(f"epoch {ep + 1:02d}  loss {tl / len(xtr):.3f}  test acc {acc:.3f}")
    net.cpu()
    os.makedirs(cfg.MODEL_DIR, exist_ok=True)
    torch.save(net.state_dict(), MODEL_PATH)

    prob = predict(net, xte); pred = prob.argmax(1)
    cm = np.zeros((len(CLASSES),) * 2, int)
    np.add.at(cm, (yte, pred), 1)
    tp = np.diag(cm); prec = tp / np.maximum(cm.sum(0), 1); rec = tp / np.maximum(cm.sum(1), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    rep = dict(test_accuracy=float((pred == yte).mean()), macro_f1=float(f1.mean()),
               household_only_accuracy=float((pred[yte < OTHER] == yte[yte < OTHER]).mean()),
               classes=CLASSES, precision=prec.tolist(), recall=rec.tolist(), f1=f1.tolist(),
               confusion_matrix=cm.tolist(), n_train=len(xtr), n_test=len(xte), history=hist,
               note="Test set = official CIFAR-100 test images of the 10 household classes (100 each) + "
                    "1000 random test images from the other 90 classes." if not a.fake else "FAKE DATA SMOKE TEST")
    out = os.path.join(cfg.OUTPUT_DIR, "cifar"); os.makedirs(out, exist_ok=True)
    json.dump(rep, open(os.path.join(out, "cifar_report.json"), "w"), indent=2)

    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(8, 7)); ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, f"{norm[i, j] * 100:.0f}", ha="center", va="center", fontsize=8,
                    color="white" if norm[i, j] > .5 else "black")
    ax.set_xticks(range(len(CLASSES))); ax.set_xticklabels(CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(len(CLASSES))); ax.set_yticklabels(CLASSES)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(f"CIFAR-100 household subset — acc {rep['test_accuracy']:.3f}")
    fig.tight_layout(); fig.savefig(os.path.join(out, "confusion_matrix.png"), dpi=130); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4)); ax.bar(CLASSES, f1); ax.set_ylabel("F1"); ax.set_ylim(0, 1)
    plt.xticks(rotation=45, ha="right"); fig.tight_layout(); fig.savefig(os.path.join(out, "per_class_f1.png"), dpi=130); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 4)); ax.plot([h["epoch"] for h in hist], [h["test_acc"] for h in hist], "o-")
    ax.set_xlabel("epoch"); ax.set_ylabel("test accuracy"); fig.tight_layout()
    fig.savefig(os.path.join(out, "training_curves.png"), dpi=130); plt.close(fig)
    print(f"\ntest acc {rep['test_accuracy']:.3f} | macro-F1 {rep['macro_f1']:.3f} | household-only acc {rep['household_only_accuracy']:.3f}")
    print(f"saved {MODEL_PATH} and figures in {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--fake", action="store_true")
    main(ap.parse_args())
