import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("imdb.csv.csv")

print("First 5 Rows")
print(df.head())

print("\nDataset Information")
print(df.info())

print("\nMissing Values")
print(df.isnull().sum())

df = df.drop_duplicates()

df["score"] = pd.to_numeric(df["score"], errors="coerce")
df["budget_x"] = pd.to_numeric(df["budget_x"], errors="coerce")
df["revenue"] = pd.to_numeric(df["revenue"], errors="coerce")

df["score"].fillna(df["score"].mean(), inplace=True)
df["budget_x"].fillna(df["budget_x"].median(), inplace=True)
df["revenue"].fillna(df["revenue"].median(), inplace=True)

print("\nStatistical Summary")
print(df.describe())

print("\nCorrelation Matrix")
print(df[["score", "budget_x", "revenue"]].corr())

plt.figure(figsize=(8,5))
plt.hist(df["score"], bins=10, edgecolor="black")
plt.title("Distribution of Movie Scores")
plt.xlabel("Score")
plt.ylabel("Frequency")
plt.show()

plt.figure(figsize=(8,5))
plt.hist(df["revenue"], bins=15, edgecolor="black")
plt.title("Distribution of Revenue")
plt.xlabel("Revenue")
plt.ylabel("Frequency")
plt.show()

country = df["country"].value_counts().head(10)

plt.figure(figsize=(10,6))
country.plot(kind="bar")
plt.title("Top 10 Countries by Number of Movies")
plt.xlabel("Country")
plt.ylabel("Movies")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

genre = df["genre"].value_counts().head(10)

plt.figure(figsize=(10,6))
genre.plot(kind="bar")
plt.title("Top 10 Genres")
plt.xlabel("Genre")
plt.ylabel("Movies")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

plt.figure(figsize=(8,6))
plt.scatter(df["budget_x"], df["revenue"])
plt.title("Budget vs Revenue")
plt.xlabel("Budget")
plt.ylabel("Revenue")
plt.show()

plt.figure(figsize=(8,6))
plt.scatter(df["score"], df["revenue"])
plt.title("Score vs Revenue")
plt.xlabel("Score")
plt.ylabel("Revenue")
plt.show()

print("\nTop 10 Highest Rated Movies")
print(df[["names", "score"]].sort_values(by="score", ascending=False).head(10))

print("\nTop 10 Highest Revenue Movies")
print(df[["names", "revenue"]].sort_values(by="revenue", ascending=False).head(10))