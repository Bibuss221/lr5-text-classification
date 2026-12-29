"""Фиксирует разбиение на обучающую и тестовую выборки (стратифицированно, seed=42)
и сохраняет его в data/split.csv. Запускается один раз до экспериментов."""
import csv, random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "movie_reviews"
SEED, TEST_PER_CLASS = 42, 200

rows = []
rng = random.Random(SEED)
for label in ("neg", "pos"):
    files = sorted(p.name for p in (RAW / label).glob("*.txt"))
    rng.shuffle(files)
    test = set(files[:TEST_PER_CLASS])
    for name in sorted(files):
        doc_id = f"{label}/{name}"
        rows.append((doc_id, label, "test" if name in test else "train"))

with open(ROOT / "data" / "split.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["doc_id", "label", "split"])
    w.writerows(rows)
print("train:", sum(r[2] == "train" for r in rows), "test:", sum(r[2] == "test" for r in rows))
