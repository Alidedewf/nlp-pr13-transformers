"""Общие функции: загрузка IMDb, разбиение, токенизация, метрики, фиксация seed."""
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
CACHE = ROOT / "data"
RESULTS.mkdir(exist_ok=True)
CACHE.mkdir(exist_ok=True)

SEED = 42
MAX_LEN = 128
TOKENIZER_NAME = "bert-base-uncased"

# Размеры подвыборок (работа выполнялась на CPU, поэтому используется часть IMDb)
N_TRAIN = 20000   # обучающая часть для собственного трансформера
N_VAL = 2000      # валидация (отделена от train)
N_TEST = 5000     # тест (из официальной тестовой части IMDb)
N_TEST_COMMON = 2000  # общая тестовая подвыборка для сравнения с BERT


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_splits():
    """Возвращает dict с train/val/test (тексты и метки) с фиксированным seed."""
    from datasets import load_dataset

    ds = load_dataset("stanfordnlp/imdb")
    train = ds["train"].shuffle(seed=SEED)
    test = ds["test"].shuffle(seed=SEED)
    return {
        "train": train.select(range(N_TRAIN)),
        "val": train.select(range(N_TRAIN, N_TRAIN + N_VAL)),
        "test": test.select(range(N_TEST)),
    }


def tokenized_tensors():
    """Токенизация BERT-токенизатором (та же, что и в части A), с кэшем на диске."""
    path = CACHE / f"imdb_tok_{MAX_LEN}.pt"
    if path.exists():
        return torch.load(path)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
    splits = load_splits()
    out = {}
    for name, d in splits.items():
        enc = tok(list(d["text"]), truncation=True, padding="max_length", max_length=MAX_LEN,
                  return_tensors="pt")
        out[name] = {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"],
                     "labels": torch.tensor(d["label"])}
    out["vocab_size"] = tok.vocab_size
    torch.save(out, path)
    return out


def metrics(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    return {"accuracy": round(float(acc), 4), "precision": round(float(p), 4),
            "recall": round(float(r), 4), "f1": round(float(f1), 4)}


def save_json(obj, name):
    with open(RESULTS / name, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)


class Timer:
    def __enter__(self):
        self.t = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.sec = time.perf_counter() - self.t


def cpu_info():
    return {"device": "cuda" if torch.cuda.is_available() else "cpu",
            "torch": torch.__version__, "threads": torch.get_num_threads(),
            "cpu": os.environ.get("PROCESSOR_IDENTIFIER", "")}
