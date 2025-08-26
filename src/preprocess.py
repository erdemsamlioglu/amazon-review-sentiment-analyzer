import pandas as pd

def load_and_label_data(path: str, drop_neutral=True):
    df = pd.read_csv(path)
    df = df[["reviews.rating", "reviews.text"]].dropna()

    if drop_neutral:
        df = df[df["reviews.rating"] != 3]

    df["label"] = df["reviews.rating"].apply(
        lambda x: "positive" if x >= 4 else "negative"
    )

    return df[["reviews.text", "label"]]
