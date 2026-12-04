# Практическая работа 13–14. Using Pre-Trained Transformers / Build-a-Transformer

Классификация тональности отзывов IMDb:
- **Часть A** — дообучение предобученного `bert-base-uncased` (Hugging Face Transformers);
- **Часть B** — собственный encoder-only трансформер на PyTorch, написанный с нуля
  (позиционные кодировки, scaled dot-product attention, multi-head attention, FFN, add & norm);
- **Часть C** — эксперименты: позиционные кодировки (sin / learnable), число голов (1, 2, 4, 8),
  регуляризация (dropout, weight decay), scheduler (linear / cosine), размер модели.

## Структура

| Файл | Назначение |
|---|---|
| `common.py` | загрузка IMDb, фиксированное разбиение (seed = 42), токенизация, метрики |
| `part_a_bert.py` | часть A: fine-tuning BERT (AdamW, lr 2e-5, batch 16, max_len 128) |
| `model.py` | часть B: `SinusoidalPositionalEncoding`, `LearnablePositionalEncoding`, `scaled_dot_product_attention`, `MultiHeadAttention`, `FeedForward`, `TransformerBlock`, `SimpleTransformerClassifier` |
| `train_simple.py` | обучение собственного трансформера с параметрами из командной строки |
| `run_experiments.sh` | все прогоны частей B и C |
| `plots.py` | графики loss/accuracy по эпохам и сводная таблица `results/summary.csv` |
| `results/` | JSON с историей обучения и метриками каждого прогона, логи |
| `figures/` | графики |

## Запуск

```bash
pip install -r requirements.txt
python part_a_bert.py --train 3000 --val 500 --epochs 2 --lr 2e-5   # часть A (~40 мин на CPU)
bash run_experiments.sh                                              # части B и C
python plots.py                                                      # графики и summary.csv
```

Отдельный прогон собственного трансформера:

```bash
python train_simple.py --tag my --pos learn --heads 8 --d_model 128 --layers 2 --epochs 4
```

## Данные

IMDb (`stanfordnlp/imdb`): 25 000 обучающих и 25 000 тестовых отзывов, классы сбалансированы.
Так как обучение выполнялось на CPU (без GPU), использовались подвыборки с фиксированным seed:
- собственный трансформер: 10 000 train, 2 000 validation (из train), тест — 2 000 и 5 000 отзывов из test;
- BERT: 3 000 train, 500 validation, тест — те же 2 000 отзывов.

Все модели используют токенизатор `bert-base-uncased`, `max_len = 128`.
