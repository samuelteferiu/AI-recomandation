
import os
import pandas as pd

DATA_DIR = os.path.join(
    os.path.dirname(__file__),
    "..",
    "data"
)

movies_path = os.path.join(DATA_DIR, "movies.csv")
ratings_path = os.path.join(DATA_DIR, "ratings.csv")

print("=" * 55)
print("AI MOVIE DISCOVERY ENGINE - DATASET INSPECTION")
print("=" * 55)

# Check whether the files exist
for path in [movies_path, ratings_path]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing dataset: {path}")

# Inspect movies
print("\n1. MOVIES DATASET")

movies = pd.read_csv(movies_path)

print("Number of movies:", len(movies))
print("Columns:", movies.columns.tolist())
print("\nFirst 5 movies:")
print(movies.head())

print("\nMissing values:")
print(movies.isnull().sum())

# Inspect ratings without loading the entire large file
print("\n2. RATINGS DATASET")

ratings_sample = pd.read_csv(ratings_path, nrows=5)

print("Columns:", ratings_sample.columns.tolist())
print("\nFirst 5 ratings:")
print(ratings_sample)

print("\nDataset inspection completed!")
