import pandas as pd

a = pd.read_csv("/mnt/data/BOOHOO.csv")
b = pd.read_csv("/mnt/data/teehheee (1).csv")

df = pd.concat([a, b], ignore_index=True)
df.to_csv("/mnt/data/camp_training_footprints.csv", index=False)

print(df["label"].value_counts())
