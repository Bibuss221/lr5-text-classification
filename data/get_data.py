"""Скачивает корпус Sentiment Polarity Dataset v2.0 (Pang & Lee, 2004) в поставке NLTK,
проверяет контрольную сумму и распаковывает в data/raw/movie_reviews/."""
import hashlib, sys, urllib.request, zipfile
from pathlib import Path

URL = "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/movie_reviews.zip"
SHA256 = "a41211ae685019137410268134db6a1a14428c89b671eb83056151a878539008"
DATA = Path(__file__).resolve().parent
ZIP = DATA / "raw" / "movie_reviews.zip"

def main():
    ZIP.parent.mkdir(parents=True, exist_ok=True)
    if not ZIP.exists():
        print("Скачивание", URL)
        urllib.request.urlretrieve(URL, ZIP)
    digest = hashlib.sha256(ZIP.read_bytes()).hexdigest()
    if digest != SHA256:
        sys.exit(f"Контрольная сумма не совпала: {digest}")
    with zipfile.ZipFile(ZIP) as z:
        z.extractall(ZIP.parent)
    n_pos = len(list((ZIP.parent / "movie_reviews" / "pos").glob("*.txt")))
    n_neg = len(list((ZIP.parent / "movie_reviews" / "neg").glob("*.txt")))
    print(f"Готово: pos={n_pos}, neg={n_neg}")

if __name__ == "__main__":
    main()
