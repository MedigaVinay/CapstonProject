import pandas as pd

df = pd.read_csv("data/merge_pairs.csv")
print(df["label"].value_counts())
