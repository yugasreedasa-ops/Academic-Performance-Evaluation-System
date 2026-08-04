import pandas as pd

df = pd.read_csv("data/raw/studentperformance.csv", sep=";")

print(df.head())
print(df.describe())
print(df.info())
print(df.columns)