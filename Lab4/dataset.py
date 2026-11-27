import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from tqdm import tqdm

BASE_DATA_DIR = "../Lab1/openalex_papers.csv"
LABEL = {
        "Computer Science" : 0,
        "Medicine": 1,
        "Economics, Econometrics and Finance": 2,
        "Psychology": 3,
        "Physics and Astronomy": 4,
        "Chemistry": 5,
        "Mathematics": 6,
        "Environmental Science": 7,
        "Engineering": 8,
        "Social Sciences": 9
}

SPLIT_RATIO = {"train": (0.0, 0.7), "val": (0.7, 0.8), "test": (0.8, 1.0)}
 
df = pd.read_csv(BASE_DATA_DIR)
df = df.dropna(subset=["Tiêu đề", "Nhãn"])
df = df.drop_duplicates(subset=["Tiêu đề"])
df = df[df["Nhãn"].isin(LABEL)]

def get_titles(label_name: str, split: str):
        titles = df[df["Nhãn"] == label_name]["Tiêu đề"].str.lower().values
        idx = np.random.default_rng(42).permutation(len(titles))
        start, end = SPLIT_RATIO[split]
        return titles[idx[int(start * len(titles)):int(end * len(titles))]]

vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=2, sublinear_tf=True)
vectorizer.fit([t for label_name in LABEL for t in get_titles(label_name, "train")])

def format_data(split: str = "train"):
        X = []
        y = []

        for label_name in tqdm(LABEL, desc=f"Reading {split} data"):
                for title in get_titles(label_name, split):
                        X.append(vectorizer.transform([title]).toarray()[0])
                        y.append(LABEL[label_name])
        X = np.stack(X)
        y = np.stack(y)

        idx = np.random.default_rng(42).permutation(len(y))

        return X[idx], y[idx]

