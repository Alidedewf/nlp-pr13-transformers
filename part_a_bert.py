"""Часть A — дообучение (fine-tuning) предобученного BERT на IMDb.

Запуск:  python part_a_bert.py --model bert-base-uncased --train 4000 --epochs 2 --lr 2e-5
"""
import argparse
import sys

import torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForSequenceClassification, get_linear_schedule_with_warmup

from common import (N_TEST_COMMON, Timer, cpu_info, metrics, save_json, set_seed,
                    tokenized_tensors)

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="bert-base-uncased")
ap.add_argument("--train", type=int, default=4000)
ap.add_argument("--val", type=int, default=500)
ap.add_argument("--epochs", type=int, default=2)
ap.add_argument("--lr", type=float, default=2e-5)
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--threads", type=int, default=6)
ap.add_argument("--tag", default="bert")
args = ap.parse_args()

torch.set_num_threads(args.threads)
set_seed()
data = tokenized_tensors()


def subset(split, n):
    d = data[split]
    return TensorDataset(d["input_ids"][:n], d["attention_mask"][:n], d["labels"][:n])


train_dl = DataLoader(subset("train", args.train), batch_size=args.bs, shuffle=True)
val_dl = DataLoader(subset("val", args.val), batch_size=32)
test_dl = DataLoader(subset("test", N_TEST_COMMON), batch_size=32)

model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=2)
n_params = sum(p.numel() for p in model.parameters())
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
total = len(train_dl) * args.epochs
sched = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)


@torch.no_grad()
def evaluate(dl):
    model.eval()
    ys, ps, loss_sum, n = [], [], 0.0, 0
    for ids, mask, y in dl:
        out = model(input_ids=ids, attention_mask=mask, labels=y)
        loss_sum += out.loss.item() * len(y)
        n += len(y)
        ps += out.logits.argmax(-1).tolist()
        ys += y.tolist()
    return loss_sum / n, metrics(ys, ps)


print(f"{args.model}: параметров {n_params/1e6:.1f} млн; train={args.train}, epochs={args.epochs}, "
      f"lr={args.lr}, bs={args.bs}, max_len=128, устройство: {cpu_info()['device']}")
history = []
step = 0
with Timer() as t_all:
    for ep in range(1, args.epochs + 1):
        model.train()
        tr_loss, tr_n, correct = 0.0, 0, 0
        with Timer() as t_ep:
            for ids, mask, y in train_dl:
                out = model(input_ids=ids, attention_mask=mask, labels=y)
                out.loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
                tr_loss += out.loss.item() * len(y)
                tr_n += len(y)
                correct += (out.logits.argmax(-1) == y).sum().item()
                step += 1
                if step % 25 == 0:
                    print(f"  эпоха {ep} шаг {step}/{total} loss={tr_loss/tr_n:.4f}")
        vl, vm = evaluate(val_dl)
        rec = {"epoch": ep, "train_loss": round(tr_loss / tr_n, 4), "train_acc": round(correct / tr_n, 4),
               "val_loss": round(vl, 4), **{f"val_{k}": v for k, v in vm.items()},
               "epoch_time_s": round(t_ep.sec, 1)}
        history.append(rec)
        print("ЭПОХА", rec)
        save_json({"args": vars(args), "history": history}, f"{args.tag}_partial.json")

with Timer() as t_inf:
    test_loss, tm = evaluate(test_dl)
res = {"model": args.model, "args": vars(args), "params": n_params, "env": cpu_info(),
       "history": history, "train_time_s": round(t_all.sec, 1),
       "test": tm, "test_loss": round(test_loss, 4), "test_n": N_TEST_COMMON,
       "inference_ms_per_review": round(1000 * t_inf.sec / N_TEST_COMMON, 2)}
save_json(res, f"{args.tag}.json")
print("ТЕСТ", tm, f"обучение {t_all.sec:.0f} c, инференс {res['inference_ms_per_review']} мс/отзыв")
print("DONE")
