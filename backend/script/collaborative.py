
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================
# 1. PROJECT PATHS AND SETTINGS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"

MOVIES_PATH = DATA_DIR / "processed_movies.csv"
RATINGS_PATH = DATA_DIR / "processed_ratings.csv"

MODEL_PATH = MODEL_DIR / "collaborative_model.pkl"

RESULTS_PER_PAGE = 10

MODEL_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. LOAD THE PROCESSED DATA
# ============================================================

def load_data():

    print("\nLoading movie and rating datasets...")

    if not MOVIES_PATH.exists():
        raise FileNotFoundError(
            f"Movie dataset not found: {MOVIES_PATH}"
        )

    if not RATINGS_PATH.exists():
        raise FileNotFoundError(
            f"Rating dataset not found: {RATINGS_PATH}"
        )

    movies = pd.read_csv(MOVIES_PATH)

    ratings = pd.read_csv(
        RATINGS_PATH,
        usecols=["userId", "movieId", "rating"]
    )

    required_movie_columns = {
        "movieId",
        "title",
        "genres"
    }

    required_rating_columns = {
        "userId",
        "movieId",
        "rating"
    }

    if not required_movie_columns.issubset(movies.columns):
        raise ValueError(
            "The processed movie dataset is missing required columns."
        )

    if not required_rating_columns.issubset(ratings.columns):
        raise ValueError(
            "The processed rating dataset is missing required columns."
        )

    movies["movieId"] = pd.to_numeric(
        movies["movieId"],
        errors="coerce"
    )

    ratings["movieId"] = pd.to_numeric(
        ratings["movieId"],
        errors="coerce"
    )

    ratings["userId"] = pd.to_numeric(
        ratings["userId"],
        errors="coerce"
    )

    ratings["rating"] = pd.to_numeric(
        ratings["rating"],
        errors="coerce"
    )

    movies = movies.dropna(
        subset=["movieId", "title"]
    ).copy()

    ratings = ratings.dropna(
        subset=["userId", "movieId", "rating"]
    ).copy()

    movies["movieId"] = movies["movieId"].astype(int)
    ratings["movieId"] = ratings["movieId"].astype(int)
    ratings["userId"] = ratings["userId"].astype(int)

    # Keep only ratings for movies in the processed movie dataset.
    valid_movie_ids = set(movies["movieId"])

    ratings = ratings[
        ratings["movieId"].isin(valid_movie_ids)
    ].copy()

    # Remove duplicate movie records.
    movies = movies.drop_duplicates(
        subset="movieId"
    ).reset_index(drop=True)

    print(f"Movies loaded: {len(movies):,}")
    print(f"Ratings loaded: {len(ratings):,}")
    print(f"Unique users: {ratings['userId'].nunique():,}")

    return movies, ratings


# ============================================================
# 3. BUILD THE USER-MOVIE RATING MATRIX
# ============================================================

def build_rating_matrix(movies, ratings):

    print("\nBuilding the collaborative filtering matrix...")

    # Assign each movie a matrix row.
    movie_ids = movies["movieId"].tolist()

    # Assign each user a matrix column.
    user_ids = sorted(ratings["userId"].unique())

    movie_to_index = {
        movie_id: index
        for index, movie_id in enumerate(movie_ids)
    }

    user_to_index = {
        user_id: index
        for index, user_id in enumerate(user_ids)
    }

    # Convert actual IDs into matrix positions.
    row_indices = ratings["movieId"].map(
        movie_to_index
    ).to_numpy()

    column_indices = ratings["userId"].map(
        user_to_index
    ).to_numpy()

    rating_values = ratings["rating"].to_numpy(
        dtype=np.float32
    )

    # Rows represent movies.
    # Columns represent users.
    # Values represent user ratings.
    rating_matrix = csr_matrix(
        (
            rating_values,
            (row_indices, column_indices)
        ),
        shape=(len(movie_ids), len(user_ids)),
        dtype=np.float32
    )

    print(f"Matrix dimensions: {rating_matrix.shape}")
    print(f"Stored ratings: {rating_matrix.nnz:,}")

    return (
        rating_matrix,
        movie_ids,
        user_ids,
        movie_to_index,
        user_to_index
    )


# ============================================================
# 4. SAVE THE TRAINED MODEL
# ============================================================

def train_model():

    movies, ratings = load_data()

    (
        rating_matrix,
        movie_ids,
        user_ids,
        movie_to_index,
        user_to_index
    ) = build_rating_matrix(movies, ratings)

    model = {
        "rating_matrix": rating_matrix,
        "movie_ids": movie_ids,
        "user_ids": user_ids,
        "movie_to_index": movie_to_index,
        "user_to_index": user_to_index,
        "movies": movies
    }

    print("\nSaving collaborative filtering model...")

    joblib.dump(
        model,
        MODEL_PATH,
        compress=3
    )

    print(f"Model saved to: {MODEL_PATH}")

    return model


# ============================================================
# 5. LOAD THE TRAINED MODEL
# ============================================================

def load_model():

    if MODEL_PATH.exists():

        print("\nLoading existing collaborative model...")

        return joblib.load(MODEL_PATH)

    print("\nNo trained collaborative model found.")

    return train_model()


# ============================================================
# 6. GET RECOMMENDATIONS FOR A USER
# ============================================================

def recommend_for_user(user_id, top_n=10):

    model = load_model()

    rating_matrix = model["rating_matrix"]
    movie_ids = model["movie_ids"]
    user_to_index = model["user_to_index"]
    movie_to_index = model["movie_to_index"]
    movies = model["movies"]

    if user_id not in user_to_index:

        print("\nThis user ID does not exist in the dataset.")

        return pd.DataFrame()

    user_index = user_to_index[user_id]

    # Find the movies already rated by this user.
    user_rating_row = rating_matrix[:, user_index].tocoo()

    watched_indices = user_rating_row.row
    watched_ratings = user_rating_row.data

    if len(watched_indices) == 0:

        print("\nThis user has no recorded ratings.")

        return pd.DataFrame()

    print(
        f"\nUser {user_id} has rated "
        f"{len(watched_indices)} movies."
    )

    # Compare every movie with the movies rated by this user.
    # The result contains one similarity score for each
    # candidate movie and each movie already rated.
    similarities = cosine_similarity(
        rating_matrix,
        rating_matrix[watched_indices]
    )

    # Center ratings around the user's average rating.
    user_average = np.mean(watched_ratings)

    rating_weights = watched_ratings - user_average

    # Combine similarity scores with the user's rating preferences.
    scores = similarities @ rating_weights

    # Give more importance to movies that have several
    # similar rated movies.
    similarity_totals = similarities.sum(axis=1)

    scores = np.divide(
        scores,
        similarity_totals,
        out=np.zeros_like(scores, dtype=float),
        where=similarity_totals != 0
    )

    # Do not recommend movies the user has already rated.
    scores[watched_indices] = -np.inf

    # Select the highest-scoring movie positions.
    recommendation_indices = np.argsort(scores)[::-1]

    recommendation_indices = recommendation_indices[
        np.isfinite(scores[recommendation_indices])
    ][:top_n]

    recommended_movie_ids = [
        movie_ids[index]
        for index in recommendation_indices
    ]

    recommendations = movies[
        movies["movieId"].isin(recommended_movie_ids)
    ].copy()

    # Preserve the recommendation ranking.
    recommendation_order = {
        movie_id: position
        for position, movie_id in enumerate(recommended_movie_ids)
    }

    recommendations["recommendation_score"] = (
        recommendations["movieId"].map(
            lambda movie_id: scores[
                movie_to_index[movie_id]
            ]
        )
    )

    recommendations["_order"] = (
        recommendations["movieId"].map(
            recommendation_order
        )
    )

    recommendations = recommendations.sort_values(
        "_order"
    )

    return recommendations.drop(
        columns="_order"
    ).reset_index(drop=True)


# ============================================================
# 7. DISPLAY RECOMMENDATIONS
# ============================================================

def display_recommendations(recommendations):

    if recommendations.empty:

        print("\nNo recommendations available.")

        return

    print("\n" + "=" * 65)
    print("COLLABORATIVE FILTERING RECOMMENDATIONS")
    print("=" * 65)

    for index, row in recommendations.iterrows():

        print(f"\n{index + 1}. {row['title']}")

        print(f"   Genres: {row['genres']}")

        print(
            "   Recommendation score: "
            f"{row['recommendation_score']:.4f}"
        )

        if "average_rating" in row.index:
            if pd.notna(row["average_rating"]):
                print(
                    f"   Average rating: "
                    f"{row['average_rating']:.2f}/5"
                )

        if "rating_count" in row.index:
            if pd.notna(row["rating_count"]):
                print(
                    f"   Number of ratings: "
                    f"{int(row['rating_count']):,}"
                )


# ============================================================
# 8. MAIN APPLICATION
# ============================================================

def main():

    print("\n" + "=" * 65)
    print("AI MOVIE DISCOVERY ENGINE")
    print("COLLABORATIVE FILTERING")
    print("=" * 65)

    while True:

        print("\n1. Get recommendations for a user")
        print("2. Retrain collaborative model")
        print("3. Exit")

        choice = input("\nChoose an option: ").strip()

        if choice == "1":

            user_input = input(
                "\nEnter a user ID: "
            ).strip()

            if not user_input.isdigit():

                print("\nPlease enter a valid numeric user ID.")

                continue

            user_id = int(user_input)

            recommendations = recommend_for_user(
                user_id,
                top_n=10
            )

            display_recommendations(recommendations)

        elif choice == "2":

            train_model()

        elif choice == "3":

            print("\nClosing collaborative filtering.")

            break

        else:

            print("\nInvalid option. Please try again.")


if __name__ == "__main__":
    main()
