"""ЛР5. Наивный байесовский классификатор (А) против логистической регрессии (Б)
на одних и тех же частотных признаках (мешок слов). Корпус: movie_reviews v2.0.

Запуск из корня репозитория:  python scripts/run_experiment.py
Результаты: results/*.csv, plots/*.png
"""
import csv, json, math, platform
from pathlib import Path

import numpy as np
import sklearn
from scipy.stats import binomtest
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "movie_reviews"
RES, PLOTS = ROOT / "results", ROOT / "plots"
RES.mkdir(exist_ok=True); PLOTS.mkdir(exist_ok=True)
SEED = 42

# ---- Общие условия для А и Б (фиксированы до запуска, на тесте не подбирались) ----
VECTORIZER = dict(lowercase=True, token_pattern=r"(?u)\b\w\w+\b", min_df=2)  # словарь только по train
MODEL_A = lambda: MultinomialNB(alpha=1.0)                                     # сглаживание Лапласа
MODEL_B = lambda: LogisticRegression(C=1.0, solver="liblinear", max_iter=1000)  # L2-регуляризация

def load():
    split = list(csv.DictReader(open(ROOT / "data" / "split.csv", encoding="utf-8")))
    texts = {r["doc_id"]: (RAW / r["doc_id"]).read_text(encoding="utf-8") for r in split}
    return split, texts

def fit_predict(train_texts, y_train, test_texts):
    vec = CountVectorizer(**VECTORIZER)
    X_train = vec.fit_transform(train_texts)
    X_test = vec.transform(test_texts)
    a, b = MODEL_A().fit(X_train, y_train), MODEL_B().fit(X_train, y_train)
    return vec, a, b, X_test

def main():
    split, texts = load()
    train = [r for r in split if r["split"] == "train"]
    test = [r for r in split if r["split"] == "test"]
    y_train = np.array([1 if r["label"] == "pos" else 0 for r in train])
    y_test = np.array([1 if r["label"] == "pos" else 0 for r in test])
    vec, a, b, X_test = fit_predict([texts[r["doc_id"]] for r in train], y_train,
                                    [texts[r["doc_id"]] for r in test])
    pa, pb = a.predict(X_test), b.predict(X_test)
    proba_a, proba_b = a.predict_proba(X_test)[:, 1], b.predict_proba(X_test)[:, 1]
    analyzer = vec.build_analyzer()

    # ---- Ответы по каждому примеру ----
    lab = lambda v: "pos" if v == 1 else "neg"
    with open(RES / "predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["doc_id", "input_file", "n_tokens", "gold", "pred_A_nb", "pred_B_logreg",
                    "correct_A", "correct_B", "p_pos_A", "p_pos_B"])
        for i, r in enumerate(test):
            w.writerow([r["doc_id"], f"data/raw/movie_reviews/{r['doc_id']}",
                        len(analyzer(texts[r["doc_id"]])), lab(y_test[i]), lab(pa[i]), lab(pb[i]),
                        int(pa[i] == y_test[i]), int(pb[i] == y_test[i]),
                        f"{proba_a[i]:.4f}", f"{proba_b[i]:.4f}"])

    # ---- Сводка ----
    ca, cb = (pa == y_test), (pb == y_test)
    n = len(y_test)
    both = int(np.sum(ca & cb)); only_a = int(np.sum(ca & ~cb)); only_b = int(np.sum(~ca & cb)); none = int(np.sum(~ca & ~cb))
    mcnemar_p = binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0

    def confusion(pred):
        return {f"{lab(t)}->{lab(p)}": int(np.sum((y_test == t) & (pred == p))) for t in (0, 1) for p in (0, 1)}

    summary = [
        ["metric", "A_naive_bayes", "B_logistic_regression", "difference_B_minus_A"],
        ["test_size", n, n, ""],
        ["correct", int(ca.sum()), int(cb.sum()), int(cb.sum() - ca.sum())],
        ["accuracy", f"{ca.mean():.4f}", f"{cb.mean():.4f}", f"{cb.mean() - ca.mean():+.4f}"],
    ]
    for cls in (0, 1):
        m = y_test == cls
        summary.append([f"accuracy_{lab(cls)}", f"{ca[m].mean():.4f}", f"{cb[m].mean():.4f}",
                        f"{cb[m].mean() - ca[m].mean():+.4f}"])
    with open(RES / "summary.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(summary)

    agreement = {"both_correct": both, "only_A_correct": only_a, "only_B_correct": only_b,
                 "both_wrong": none, "mcnemar_exact_p": round(float(mcnemar_p), 4),
                 "confusion_A": confusion(pa), "confusion_B": confusion(pb)}
    (RES / "agreement.json").write_text(json.dumps(agreement, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---- Наиболее весомые признаки обеих моделей ----
    names = np.array(vec.get_feature_names_out())
    nb_ratio = a.feature_log_prob_[1] - a.feature_log_prob_[0]
    lr_coef = b.coef_[0]
    with open(RES / "top_features.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["rank", "A_pos", "A_logratio", "A_neg", "A_logratio_neg", "B_pos", "B_coef", "B_neg", "B_coef_neg"])
        ia_p, ia_n = np.argsort(-nb_ratio)[:15], np.argsort(nb_ratio)[:15]
        ib_p, ib_n = np.argsort(-lr_coef)[:15], np.argsort(lr_coef)[:15]
        for k in range(15):
            w.writerow([k + 1, names[ia_p[k]], f"{nb_ratio[ia_p[k]]:.3f}", names[ia_n[k]], f"{nb_ratio[ia_n[k]]:.3f}",
                        names[ib_p[k]], f"{lr_coef[ib_p[k]]:.3f}", names[ib_n[k]], f"{lr_coef[ib_n[k]]:.3f}"])

    # ---- Дополнительно: кривая обучения (тот же тест, разные объемы обучения) ----
    rng = np.random.RandomState(SEED)
    pos_idx = [i for i, r in enumerate(train) if r["label"] == "pos"]
    neg_idx = [i for i, r in enumerate(train) if r["label"] == "neg"]
    train_texts = [texts[r["doc_id"]] for r in train]
    test_texts = [texts[r["doc_id"]] for r in test]
    curve = []
    for size in (50, 100, 200, 400, 800, 1600):
        reps = 1 if size == 1600 else 10
        acc_a, acc_b = [], []
        for _ in range(reps):
            if size == len(train):
                idx = list(range(len(train)))  # полная выборка в исходном порядке = основной прогон
            else:
                idx = list(rng.choice(pos_idx, size // 2, replace=False)) + list(rng.choice(neg_idx, size // 2, replace=False))
            _, ma, mb, Xt = fit_predict([train_texts[i] for i in idx], y_train[idx], test_texts)
            acc_a.append(np.mean(ma.predict(Xt) == y_test)); acc_b.append(np.mean(mb.predict(Xt) == y_test))
        curve.append((size, reps, np.mean(acc_a), np.std(acc_a), np.mean(acc_b), np.std(acc_b)))
    with open(RES / "learning_curve.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["train_size", "repeats", "acc_A_mean", "acc_A_std", "acc_B_mean", "acc_B_std"])
        for row in curve:
            w.writerow([row[0], row[1]] + [f"{v:.4f}" for v in row[2:]])

    # ---- Рисунки ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, ax = plt.subplots(figsize=(6.2, 3.4), dpi=200)
    sizes = [c[0] for c in curve]
    ax.errorbar(sizes, [100 * c[2] for c in curve], yerr=[100 * c[3] for c in curve], marker="o", capsize=3,
                color="#3b6fb6", label="А: наивный Байес")
    ax.errorbar(sizes, [100 * c[4] for c in curve], yerr=[100 * c[5] for c in curve], marker="s", capsize=3,
                color="#d0782a", label="Б: логистическая регрессия")
    ax.set_xscale("log"); ax.set_xticks(sizes); ax.set_xticklabels(sizes)
    ax.set_xlabel("Число обучающих отзывов, шт."); ax.set_ylabel("Доля правильных ответов\nна тесте (n = 400), %")
    ax.grid(alpha=0.3); ax.legend(frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig(PLOTS / "learning_curve.png"); plt.close(fig)
    from PIL import Image  # палитра из 48 цветов: тот же рисунок, файл меньше
    Image.open(PLOTS / "learning_curve.png").convert("RGB").quantize(colors=48, method=Image.Quantize.MEDIANCUT).save(PLOTS / "learning_curve.png", optimize=True)

    env = {"python": platform.python_version(), "scikit-learn": sklearn.__version__, "numpy": np.__version__,
           "seed": SEED, "vectorizer": VECTORIZER, "vocabulary_size": len(names),
           "model_A": "MultinomialNB(alpha=1.0)", "model_B": "LogisticRegression(C=1.0, solver='liblinear', max_iter=1000)"}
    (RES / "run_info.json").write_text(json.dumps(env, ensure_ascii=False, indent=2), encoding="utf-8")
    print(open(RES / "summary.csv", encoding="utf-8").read()); print(json.dumps(agreement, indent=1)); print(curve); print(env)

if __name__ == "__main__":
    main()
