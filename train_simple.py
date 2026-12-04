"""Части B и C — обучение SimpleTransformerClassifier с разными гиперпараметрами.

Пример:  python train_simple.py --tag base --pos sin --heads 4 --d_model 128 --layers 2
"""
import argparse
import math
import sys

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from common import N_TEST_COMMON, Timer, cpu_info, metrics, save_json, set_seed, tokenized_tensors
from model import SimpleTransformerClassifier

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True)
ap.add_argument("--pos", default="sin", choices=["sin", "learn"])
ap.add_argument("--heads", type=int, default=4)
ap.add_argument("--d_model", type=int, default=128)
ap.add_argument("--layers", type=int, default=2)
ap.add_argument("--d_ff", type=int, default=256)
ap.add_argument("--dropout", type=float, default=0.1)
ap.add_argument("--wd", type=float, default=0.01)
ap.add_argument("--lr", type=float, default=5e-4)
ap.add_argument("--sched", default="linear", choices=["linear", "cosine", "none"])
ap.add_argument("--epochs", type=int, default=4)
ap.add_argument("--bs", type=int, default=64)
ap.add_argument("--pool", default="mean", choices=["mean", "cls"])
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--n_train", type=int, default=10000)
args = ap.parse_args()

torch.set_num_threads(args.threads)
set_seed()
data = tokenized_tensors()
ds = {s: TensorDataset(data[s]["input_ids"], data[s]["attention_mask"], data[s]["labels"])
      for s in ("train", "val", "test")}
ds["train"] = torch.utils.data.Subset(ds["train"], range(args.n_train))
train_dl = DataLoader(ds["train"], batch_size=args.bs, shuffle=True)
val_dl = DataLoader(ds["val"], batch_size=256)
test_dl = DataLoader(ds["test"], batch_size=256)

model = SimpleTransformerClassifier(data["vocab_size"], d_model=args.d_model, n_heads=args.heads,
                                    n_layers=args.layers, d_ff=args.d_ff, dropout=args.dropout,
                                    pos=args.pos, pool=args.pool)
n_params = sum(p.numel() for p in model.parameters())
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
total = len(train_dl) * args.epochs
warm = int(0.06 * total)


def lr_lambda(step):
    if args.sched == "none":
        return 1.0
    if step < warm:
        return (step + 1) / warm
    prog = (step - warm) / max(1, total - warm)
    return max(0.0, 1 - prog) if args.sched == "linear" else 0.5 * (1 + math.cos(math.pi * prog))


sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
crit = nn.CrossEntropyLoss()


@torch.no_grad()
def evaluate(dl, limit=None):
    model.eval()
    ys, ps, ls, n = [], [], 0.0, 0
    for ids, mask, y in dl:
        logits = model(ids, mask)
        ls += crit(logits, y).item() * len(y)
        n += len(y)
        ps += logits.argmax(-1).tolist()
        ys += y.tolist()
        if limit and n >= limit:
            break
    return ls / n, metrics(ys[:limit] if limit else ys, ps[:limit] if limit else ps)


print(f"[{args.tag}] параметров {n_params/1e6:.2f} млн | {vars(args)}")
history = []
with Timer() as t_all:
    for ep in range(1, args.epochs + 1):
        model.train()
        tl, tn, tc = 0.0, 0, 0
        with Timer() as t_ep:
            for ids, mask, y in train_dl:
                logits = model(ids, mask)
                loss = crit(logits, y)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
                tl += loss.item() * len(y)
                tn += len(y)
                tc += (logits.argmax(-1) == y).sum().item()
        vl, vm = evaluate(val_dl)
        rec = {"epoch": ep, "train_loss": round(tl / tn, 4), "train_acc": round(tc / tn, 4),
               "val_loss": round(vl, 4), "val_acc": vm["accuracy"], "val_f1": vm["f1"],
               "epoch_time_s": round(t_ep.sec, 1)}
        history.append(rec)
        print(f"[{args.tag}] {rec}")

best = max(history, key=lambda r: r["val_acc"])
with Timer() as t_inf:
    _, tm_common = evaluate(test_dl, limit=N_TEST_COMMON)
_, tm_full = evaluate(test_dl)
res = {"tag": args.tag, "args": vars(args), "params": n_params, "env": cpu_info(),
       "history": history, "train_time_s": round(t_all.sec, 1), "best_val_epoch": best["epoch"],
       "test2000": tm_common, "test5000": tm_full,
       "inference_ms_per_review": round(1000 * t_inf.sec / N_TEST_COMMON, 3)}
save_json(res, f"simple_{args.tag}.json")
print(f"[{args.tag}] TEST2000 {tm_common} | TEST5000 {tm_full} | обучение {t_all.sec:.0f} c")
print("DONE")
