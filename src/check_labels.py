import pandas as pd

df = pd.read_csv("data/KDDTrain+.csv")
df["binary_label"] = df["label"].apply(lambda x: 0 if x == "normal" else 1)

print(df["binary_label"].value_counts())
