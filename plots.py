"""Графики loss/accuracy по эпохам и сводная таблица результатов (results/summary.csv)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

R = Path(__file__).parent / "results"
F = Path(__file__).parent / "figures"
F.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})

NAMES = {"base": "Базовая (sin, 4 головы)", "learn": "Обучаемые позиции", "h1": "1 голова",
         "h2": "2 головы", "h8": "8 голов", "noreg": "Без регуляризации", "reg": "Dropout 0.3 + WD 0.1",
         "cosine": "Cosine scheduler", "large": "Большая (d=256, 4 слоя)"}
runs = {}
for tag in NAMES:
    p = R / f"simple_{tag}.json"
    if p.exists():
        runs[tag] = json.loads(p.read_text(encoding="utf-8"))
bert = json.loads((R / "bert.json").read_text(encoding="utf-8")) if (R / "bert.json").exists() else None

# --- сводная таблица ---
rows = []
if bert:
    rows.append({"model": "BERT-base (fine-tuning)", "params_M": round(bert["params"] / 1e6, 1),
                 "train_n": bert["args"]["train"], "epochs": bert["args"]["epochs"],
                 "train_time_s": bert["train_time_s"], "infer_ms": bert["inference_ms_per_review"],
                 **{f"test_{k}": v for k, v in bert["test"].items()}})
for tag, r in runs.items():
    rows.append({"model": NAMES[tag], "params_M": round(r["params"] / 1e6, 2),
                 "train_n": r["args"]["n_train"], "epochs": r["args"]["epochs"],
                 "train_time_s": r["train_time_s"], "infer_ms": r["inference_ms_per_review"],
                 **{f"test_{k}": v for k, v in r["test2000"].items()},
                 "best_val_acc": max(h["val_acc"] for h in r["history"])})
df = pd.DataFrame(rows)
df.to_csv(R / "summary.csv", index=False, encoding="utf-8-sig")
print(df.to_string(index=False))


def curves(tags, fname, title):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for tag in tags:
        if tag not in runs:
            continue
        h = runs[tag]["history"]
        ep = [x["epoch"] for x in h]
        l, = ax[0].plot(ep, [x["train_loss"] for x in h], "--", alpha=0.7)
        ax[0].plot(ep, [x["val_loss"] for x in h], "-o", color=l.get_color(), label=NAMES[tag])
        ax[1].plot(ep, [x["train_acc"] for x in h], "--", color=l.get_color(), alpha=0.7)
        ax[1].plot(ep, [x["val_acc"] for x in h], "-o", color=l.get_color(), label=NAMES[tag])
    ax[0].set_title("Loss (пунктир — train, линия — val)")
    ax[1].set_title("Accuracy (пунктир — train, линия — val)")
    for a in ax:
        a.set_xlabel("Эпоха")
        a.grid(alpha=0.3)
        a.set_xticks(range(1, 5))
    ax[1].legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(F / fname, dpi=150)
    plt.close(fig)


curves(["base", "learn"], "c1_pos_encoding.png", "Синусоидальные и обучаемые позиционные кодировки")
curves(["h1", "h2", "base", "h8"], "c2_heads.png", "Влияние числа голов внимания (d_model = 128)")
curves(["noreg", "base", "reg", "cosine"], "c3_regularization.png", "Регуляризация и scheduler")
curves(["base", "large"], "b3_size.png", "Влияние размера модели")

# --- BERT по эпохам ---
if bert:
    h = bert["history"]
    ep = [x["epoch"] for x in h]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    ax[0].plot(ep, [x["train_loss"] for x in h], "--o", label="train")
    ax[0].plot(ep, [x["val_loss"] for x in h], "-o", label="val")
    ax[1].plot(ep, [x["train_acc"] for x in h], "--o", label="train")
    ax[1].plot(ep, [x["val_accuracy"] for x in h], "-o", label="val accuracy")
    ax[1].plot(ep, [x["val_f1"] for x in h], "-s", label="val F1")
    ax[0].set_title("BERT: loss")
    ax[1].set_title("BERT: accuracy / F1")
    for a in ax:
        a.set_xticks(ep)
        a.set_xlabel("Эпоха")
        a.grid(alpha=0.3)
        a.legend()
    fig.tight_layout()
    fig.savefig(F / "a_bert_curves.png", dpi=150)
    plt.close(fig)

# --- итоговое сравнение: точность и время ---
if bert and runs:
    order = [t for t in ["base", "learn", "h1", "h2", "h8", "noreg", "reg", "cosine", "large"] if t in runs]
    labels = ["BERT"] + [NAMES[t] for t in order]
    acc = [bert["test"]["accuracy"]] + [runs[t]["test2000"]["accuracy"] for t in order]
    f1 = [bert["test"]["f1"]] + [runs[t]["test2000"]["f1"] for t in order]
    fig, ax = plt.subplots(figsize=(11, 4.2))
    x = range(len(labels))
    ax.bar([i - 0.2 for i in x], acc, 0.4, label="Accuracy", color="#4C78A8")
    ax.bar([i + 0.2 for i in x], f1, 0.4, label="F1", color="#F58518")
    for i, v in enumerate(acc):
        ax.text(i - 0.2, v + 0.005, f"{v:.3f}", ha="center", fontsize=7.5)
    ax.set_xticks(list(x), labels, rotation=25, ha="right", fontsize=8.5)
    ax.set_ylim(0.6, 0.95)
    ax.set_title("Качество на общей тестовой выборке (2000 отзывов IMDb)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(F / "final_comparison.png", dpi=150)
    plt.close(fig)
print("figures saved")
