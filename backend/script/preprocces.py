
from pathlib import Path
import pandas as pd


# ==========================================
# 1. PROJECT PATHS AND CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"

MOVIES_INPUT = DATA_DIR / "movies.csv"
RATINGS_INPUT = DATA_DIR / "ratings.csv"

MOVIES_OUTPUT = DATA_DIR / "processed_movies.csv"
RATINGS_OUTPUT = DATA_DIR / "processed_ratings.csv"

CHUNK_SIZE = 500_000


# ==========================================
# 2. CHECK DATASET FILES
# ==========================================

print("=" * 60)
print("AI MOVIE DISCOVERY ENGINE - DATA PREPROCESSING")
print("=" * 60)

for file in [MOVIES_INPUT, RATINGS_INPUT]:
    if not file.exists():
        raise FileNotFoundError(f"Dataset not found: {file}")

print("\nBoth original datasets were found.")


# ==========================================
# 3. PROCESS MOVIE DATA
# ==========================================

print("\n1. PROCESSING MOVIE DATA")
print("-" * 60)

movies = pd.read_csv(MOVIES_INPUT)

original_movie_count = len(movies)

# Validate required columns
required_movie_columns = ["movieId", "title", "genres"]

missing_columns = [
    column for column in required_movie_columns
    if column not in movies.columns
]

if missing_columns:
    raise ValueError(
        f"Missing movie columns: {missing_columns}"
    )

# Remove records without movie IDs or titles
movies = movies.dropna(
    subset=["movieId", "title"]
).copy()

# Convert movie IDs to numeric values
movies["movieId"] = pd.to_numeric(
    movies["movieId"],
    errors="coerce"
)

# Remove invalid movie IDs
movies = movies.dropna(
    subset=["movieId"]
).copy()

# Ensure movie IDs are whole numbers
movies = movies[
    movies["movieId"] % 1 == 0
].copy()

movies["movieId"] = movies["movieId"].astype("int64")

# Remove duplicate movie IDs
movies = movies.drop_duplicates(
    subset=["movieId"],
    keep="first"
).copy()

# Clean movie titles
movies["title"] = (
    movies["title"]
    .astype(str)
    .str.strip()
)

# Clean genre information
movies["genres"] = (
    movies["genres"]
    .fillna("")
    .astype(str)
    .str.strip()
)

# Replace missing genre indicators
movies["genres"] = movies["genres"].replace(
    "(no genres listed)",
    ""
)

# Extract release year from movie titles
movies["year"] = pd.to_numeric(
    movies["title"].str.extract(
        r"\((\d{4})\)\s*$",
        expand=False
    ),
    errors="coerce"
).astype("Int64")

# Remove release year from the movie title
movies["clean_title"] = (
    movies["title"]
    .str.replace(
        r"\s*\(\d{4}\)\s*$",
        "",
        regex=True
    )
    .str.strip()
)

# Convert genre separators into spaces
movies["genre_text"] = movies["genres"].str.replace(
    "|",
    " ",
    regex=False
)

# Combine movie titles and genres
movies["content_text"] = (
    movies["clean_title"] + " " + movies["genre_text"]
).str.strip()

# Keep movies with usable text
movies = movies[
    movies["content_text"].str.len() > 0
].copy()

# Create a set of valid movie IDs
valid_movie_ids = set(movies["movieId"])

print("Original movies:", original_movie_count)
print("Cleaned movies:", len(movies))
print("Removed movies:", original_movie_count - len(movies))


# ==========================================
# 4. PROCESS RATINGS DATA
# ==========================================

print("\n2. PROCESSING RATINGS DATA")
print("-" * 60)

# Check the ratings CSV columns before processing
ratings_columns = pd.read_csv(
    RATINGS_INPUT,
    nrows=0
).columns.tolist()

required_rating_columns = [
    "userId",
    "movieId",
    "rating"
]

missing_rating_columns = [
    column for column in required_rating_columns
    if column not in ratings_columns
]

if missing_rating_columns:
    raise ValueError(
        f"Missing rating columns: {missing_rating_columns}"
    )

# Preserve timestamp when available
output_columns = required_rating_columns.copy()

if "timestamp" in ratings_columns:
    output_columns.append("timestamp")

# Remove previous processed output
if RATINGS_OUTPUT.exists():
    RATINGS_OUTPUT.unlink()

# Initialize processing statistics
total_ratings = 0
valid_ratings = 0
removed_ratings = 0

# Store rating totals and counts per movie
rating_sums = pd.Series(dtype="float64")
rating_counts = pd.Series(dtype="float64")

first_chunk = True

# Read the ratings dataset in chunks
for chunk_number, chunk in enumerate(
    pd.read_csv(RATINGS_INPUT, chunksize=CHUNK_SIZE),
    start=1
):

    total_ratings += len(chunk)

    # Convert IDs and ratings into numeric values
    for column in required_rating_columns:
        chunk[column] = pd.to_numeric(
            chunk[column],
            errors="coerce"
        )

    # Remove rows with missing or invalid numeric values
    chunk = chunk.dropna(
        subset=required_rating_columns
    ).copy()

    # Ensure user and movie IDs are whole numbers
    chunk = chunk[
        (chunk["userId"] % 1 == 0) &
        (chunk["movieId"] % 1 == 0)
    ].copy()

    # Keep valid MovieLens ratings between 0.5 and 5.0
    chunk = chunk[
        chunk["rating"].between(0.5, 5.0)
    ].copy()

    # Convert IDs to integers
    chunk["userId"] = chunk["userId"].astype("int64")
    chunk["movieId"] = chunk["movieId"].astype("int64")

    # Keep only ratings belonging to known movies
    chunk = chunk[
        chunk["movieId"].isin(valid_movie_ids)
    ].copy()

    # Convert timestamp when available
    if "timestamp" in chunk.columns:
        chunk["timestamp"] = pd.to_numeric(
            chunk["timestamp"],
            errors="coerce"
        )

    # Update processing statistics
    valid_ratings += len(chunk)

    # Calculate rating totals for each movie in this chunk
    chunk_sums = chunk.groupby("movieId")["rating"].sum()

    chunk_counts = chunk.groupby("movieId")["rating"].count()

    # Combine statistics from previous chunks
    rating_sums = rating_sums.add(
        chunk_sums,
        fill_value=0
    )

    rating_counts = rating_counts.add(
        chunk_counts,
        fill_value=0
    )

    # Save cleaned ratings
    chunk[output_columns].to_csv(
        RATINGS_OUTPUT,
        mode="w" if first_chunk else "a",
        header=first_chunk,
        index=False
    )

    first_chunk = False

    print(
        f"Chunk {chunk_number}: "
        f"{valid_ratings:,} valid ratings processed"
    )

# Calculate total removed ratings
removed_ratings = total_ratings - valid_ratings

# Create an empty ratings CSV with the correct headers if necessary
if first_chunk:
    pd.DataFrame(columns=output_columns).to_csv(
        RATINGS_OUTPUT,
        index=False
    )


# ==========================================
# 5. CALCULATE MOVIE RATING STATISTICS
# ==========================================

print("\n3. CALCULATING MOVIE RATING STATISTICS")
print("-" * 60)

# Create a DataFrame containing rating statistics
movie_statistics = pd.DataFrame({
    "movieId": rating_sums.index.astype("int64"),
    "rating_total": rating_sums.values,
    "rating_count": rating_counts.values
})

# Calculate average rating per movie
movie_statistics["average_rating"] = (
    movie_statistics["rating_total"] /
    movie_statistics["rating_count"]
)

# Keep only the required statistics
movie_statistics = movie_statistics[
    ["movieId", "average_rating", "rating_count"]
]

movie_statistics["rating_count"] = (
    movie_statistics["rating_count"].astype("int64")
)


# ==========================================
# 6. MERGE MOVIE INFORMATION AND RATINGS
# ==========================================

print("\n4. COMBINING MOVIE INFORMATION AND RATINGS")
print("-" * 60)

# Connect movie records with their rating statistics
movies = movies.merge(
    movie_statistics,
    on="movieId",
    how="left"
)

# Movies without ratings receive a count of zero
movies["rating_count"] = (
    movies["rating_count"]
    .fillna(0)
    .astype("int64")
)

# Keep average_rating missing for movies without ratings


# ==========================================
# 7. SAVE PROCESSED MOVIE DATA
# ==========================================

movies.to_csv(
    MOVIES_OUTPUT,
    index=False
)


# ==========================================
# 8. DISPLAY FINAL RESULTS
# ==========================================

print("\n" + "=" * 60)
print("DATA PREPROCESSING RESULTS")
print("=" * 60)

print("\nMOVIE DATA")
print("Original movies:", f"{original_movie_count:,}")
print("Processed movies:", f"{len(movies):,}")

print("\nRATINGS DATA")
print("Original ratings:", f"{total_ratings:,}")
print("Valid ratings:", f"{valid_ratings:,}")
print("Removed ratings:", f"{removed_ratings:,}")

print("\nPROCESSED MOVIE COLUMNS")
print(movies.columns.tolist())

print("\nSAMPLE PROCESSED MOVIES")
print(
    movies[
        [
            "movieId",
            "clean_title",
            "year",
            "genres",
            "average_rating",
            "rating_count"
        ]
    ].head().to_string(index=False)
)

print("\nMISSING VALUES IN MOVIE DATA")
print(movies.isnull().sum())

print("\nOUTPUT FILES")
print("Processed movies:", MOVIES_OUTPUT)
print("Processed ratings:", RATINGS_OUTPUT)

print("\nAll preprocessing tasks completed successfully!")
