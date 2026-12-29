"""Пересчет основного показателя статьи по сохраненным ответам (results/predictions.csv)
и вывод одного примера по идентификатору: python scripts/check_number.py [doc_id]"""
import csv, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
rows = list(csv.DictReader(open(ROOT / "results" / "predictions.csv", encoding="utf-8")))
n = len(rows)
a = sum(r["gold"] == r["pred_A_nb"] for r in rows)
b = sum(r["gold"] == r["pred_B_logreg"] for r in rows)
print(f"А (наивный Байес):          {a}/{n} = {a / n:.2%}")
print(f"Б (логистическая регрессия): {b}/{n} = {b / n:.2%}")
print(f"Разница Б - А: {(b - a) / n * 100:+.2f} п.п. ({b - a:+d} текстов)")
doc_id = sys.argv[1] if len(sys.argv) > 1 else "neg/cv732_13092.txt"
for r in rows:
    if r["doc_id"] == doc_id:
        print(f"\nПример {doc_id}: эталон={r['gold']}, А={r['pred_A_nb']} (p_pos={r['p_pos_A']}), "
              f"Б={r['pred_B_logreg']} (p_pos={r['p_pos_B']}), токенов={r['n_tokens']}")
