
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.sparse import csr_matrix

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================
# 1. PROJECT PATHS AND SETTINGS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"

MOVIES_PATH = DATA_DIR / "processed_movies.csv"
RATINGS_PATH = DATA_DIR / "processed_ratings.csv"

RESULTS_PATH = RESULTS_DIR / "evaluation_results.csv"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Evaluation settings.
TOP_K = 10

# Ratings of 4 or higher count as positive preferences.
RELEVANCE_THRESHOLD = 4.0

# Evaluate a sample of users to reduce runtime.
MAX_EVALUATION_USERS = 500

# Reproducible random sampling.
RANDOM_STATE = 42


# ============================================================
# 2. LOAD DATA
# ============================================================

def load_data():

    print("\nLoading datasets...")

    movies = pd.read_csv(
        MOVIES_PATH
    )

    ratings = pd.read_csv(
        RATINGS_PATH,
        usecols=[
            "userId",
            "movieId",
            "rating"
        ]
    )

    movies["movieId"] = pd.to_numeric(
        movies["movieId"],
        errors="coerce"
    )

    ratings["userId"] = pd.to_numeric(
        ratings["userId"],
        errors="coerce"
    )

    ratings["movieId"] = pd.to_numeric(
        ratings["movieId"],
        errors="coerce"
    )

    ratings["rating"] = pd.to_numeric(
        ratings["rating"],
        errors="coerce"
    )

    movies = movies.dropna(
        subset=[
            "movieId",
            "title"
        ]
    ).copy()

    ratings = ratings.dropna(
        subset=[
            "userId",
            "movieId",
            "rating"
        ]
    ).copy()

    movies["movieId"] = movies["movieId"].astype(int)

    ratings["userId"] = ratings["userId"].astype(int)

    ratings["movieId"] = ratings["movieId"].astype(int)

    movies = movies.drop_duplicates(
        subset="movieId"
    ).reset_index(drop=True)

    valid_movie_ids = set(
        movies["movieId"]
    )

    ratings = ratings[
        ratings["movieId"].isin(
            valid_movie_ids
        )
    ].copy()

    print(f"Movies: {len(movies):,}")

    print(f"Ratings: {len(ratings):,}")

    print(
        f"Users: {ratings['userId'].nunique():,}"
    )

    return movies, ratings


# ============================================================
# 3. SPLIT TRAINING AND TESTING DATA
# ============================================================

def train_test_split_ratings(
    ratings,
    test_fraction=0.20
):

    print("\nSplitting ratings into training and testing sets...")

    train_parts = []

    test_parts = []

    # Split ratings separately for every user.
    for user_id, user_ratings in ratings.groupby(
        "userId"
    ):

        # Users with fewer than 2 ratings cannot be split
        # while preserving a training rating.
        if len(user_ratings) < 2:

            train_parts.append(
                user_ratings
            )

            continue

        test_count = max(
            1,
            int(
                len(user_ratings)
                * test_fraction
            )
        )

        test_count = min(
            test_count,
            len(user_ratings) - 1
        )

        test_sample = user_ratings.sample(
            n=test_count,
            random_state=RANDOM_STATE
        )

        train_sample = user_ratings.drop(
            test_sample.index
        )

        train_parts.append(
            train_sample
        )

        test_parts.append(
            test_sample
        )

    train_ratings = pd.concat(
        train_parts,
        ignore_index=True
    )

    test_ratings = pd.concat(
        test_parts,
        ignore_index=True
    )

    print(
        f"Training ratings: "
        f"{len(train_ratings):,}"
    )

    print(
        f"Testing ratings: "
        f"{len(test_ratings):,}"
    )

    return train_ratings, test_ratings


# ============================================================
# 4. BUILD TRAINING MATRIX
# ============================================================

def build_rating_matrix(
    movies,
    train_ratings
):

    print("\nBuilding training rating matrix...")

    movie_ids = movies[
        "movieId"
    ].tolist()

    user_ids = sorted(
        train_ratings[
            "userId"
        ].unique()
    )

    movie_to_index = {
        movie_id: index
        for index, movie_id
        in enumerate(movie_ids)
    }

    user_to_index = {
        user_id: index
        for index, user_id
        in enumerate(user_ids)
    }

    row_indices = train_ratings[
        "movieId"
    ].map(
        movie_to_index
    ).to_numpy()

    column_indices = train_ratings[
        "userId"
    ].map(
        user_to_index
    ).to_numpy()

    rating_values = train_ratings[
        "rating"
    ].to_numpy(
        dtype=np.float32
    )

    rating_matrix = csr_matrix(
        (
            rating_values,
            (
                row_indices,
                column_indices
            )
        ),
        shape=(
            len(movie_ids),
            len(user_ids)
        ),
        dtype=np.float32
    )

    print(
        f"Matrix shape: "
        f"{rating_matrix.shape}"
    )

    return (
        rating_matrix,
        movie_ids,
        user_ids,
        movie_to_index,
        user_to_index
    )


# ============================================================
# 5. CALCULATE POPULARITY
# ============================================================

def calculate_popularity(
    movies,
    train_ratings
):

    print("\nCalculating popularity scores...")

    rating_stats = (
        train_ratings
        .groupby("movieId")
        .agg(
            average_rating=("rating", "mean"),
            rating_count=("rating", "count")
        )
        .reset_index()
    )

    movies = movies.merge(
        rating_stats,
        on="movieId",
        how="left"
    )

    movies["average_rating"] = (
        movies["average_rating"]
        .fillna(0)
    )

    movies["rating_count"] = (
        movies["rating_count"]
        .fillna(0)
    )

    global_mean = train_ratings[
        "rating"
    ].mean()

    minimum_votes = 50

    movies["popularity_score"] = (
        (
            movies["rating_count"]
            / (
                movies["rating_count"]
                + minimum_votes
            )
        )
        * movies["average_rating"]
        +
        (
            minimum_votes
            / (
                movies["rating_count"]
                + minimum_votes
            )
        )
        * global_mean
    )

    return movies


# ============================================================
# 6. NORMALIZE SCORES
# ============================================================

def normalize_scores(scores):

    scores = np.asarray(
        scores,
        dtype=np.float32
    )

    minimum = np.min(scores)

    maximum = np.max(scores)

    if maximum == minimum:

        return np.zeros_like(scores)

    return (
        scores - minimum
    ) / (
        maximum - minimum
    )


# ============================================================
# 7. POPULARITY RECOMMENDER
# ============================================================

def recommend_popularity(
    user_id,
    movies,
    train_ratings,
    top_k=10
):

    # Find the movies the user already rated.
    watched_movies = set(
        train_ratings.loc[
            train_ratings["userId"] == user_id,
            "movieId"
        ]
    )

    # Remove movies already watched.
    candidates = movies[
        ~movies["movieId"].isin(
            watched_movies
        )
    ].copy()

    # Rank by popularity.
    candidates = candidates.sort_values(
        by=[
            "popularity_score",
            "rating_count"
        ],
        ascending=False
    )

    return candidates[
        "movieId"
    ].head(
        top_k
    ).tolist()


# ============================================================
# 8. COLLABORATIVE RECOMMENDER
# ============================================================

def recommend_collaborative(
    user_id,
    rating_matrix,
    movie_ids,
    user_to_index,
    train_ratings,
    top_k=10
):

    if user_id not in user_to_index:

        return []

    user_index = user_to_index[
        user_id
    ]

    user_rating_row = rating_matrix[
        :, user_index
    ].tocoo()

    watched_indices = user_rating_row.row

    watched_ratings = user_rating_row.data

    if len(watched_indices) == 0:

        return []

    # Center ratings around the user's average.
    user_average = np.mean(
        watched_ratings
    )

    rating_weights = (
        watched_ratings
        - user_average
    )

    scores = np.zeros(
        rating_matrix.shape[0],
        dtype=np.float32
    )

    similarity_totals = np.zeros(
        rating_matrix.shape[0],
        dtype=np.float32
    )

    chunk_size = 5000

    # Calculate similarity in chunks.
    for start in range(
        0,
        rating_matrix.shape[0],
        chunk_size
    ):

        end = min(
            start + chunk_size,
            rating_matrix.shape[0]
        )

        similarities = cosine_similarity(
            rating_matrix[start:end],
            rating_matrix[watched_indices]
        )

        chunk_scores = (
            similarities
            @ rating_weights
        )

        chunk_totals = (
            similarities.sum(axis=1)
        )

        scores[start:end] = chunk_scores

        similarity_totals[start:end] = (
            chunk_totals
        )

    scores = np.divide(
        scores,
        similarity_totals,
        out=np.zeros_like(scores),
        where=similarity_totals != 0
    )

    # Exclude movies already rated by the user.
    scores[watched_indices] = -np.inf

    ranked_indices = np.argsort(
        scores
    )[::-1][:top_k]

    return [
        movie_ids[index]
        for index in ranked_indices
        if np.isfinite(
            scores[index]
        )
    ]


# ============================================================
# 9. CONTENT-BASED RECOMMENDER
# ============================================================

def build_content_matrix(movies):

    print("\nBuilding content-based matrix...")

    movies["genre_text"] = (
        movies["genres"]
        .fillna("")
        .astype(str)
        .str.replace(
            "|",
            " ",
            regex=False
        )
    )

    vectorizer = TfidfVectorizer(
        token_pattern=r"(?u)\b[\w-]+\b"
    )

    content_matrix = vectorizer.fit_transform(
        movies["genre_text"]
    )

    return content_matrix


def recommend_content(
    user_id,
    movies,
    train_ratings,
    content_matrix,
    movie_to_index,
    top_k=10
):

    user_ratings = train_ratings[
        train_ratings["userId"] == user_id
    ]

    if user_ratings.empty:

        return []

    user_average = user_ratings[
        "rating"
    ].mean()

    # Movies the user rated above their average
    # are considered positive preferences.
    positive_ratings = user_ratings[
        user_ratings["rating"] >= user_average
    ]

    if positive_ratings.empty:

        positive_ratings = user_ratings

    liked_indices = [
        movie_to_index[movie_id]
        for movie_id in positive_ratings[
            "movieId"
        ]
        if movie_id in movie_to_index
    ]

    if not liked_indices:

        return []

    # Create a profile using movies the user liked.
    user_profile = content_matrix[
        liked_indices
    ].mean(
        axis=0
    )

    # Convert the profile to a sparse matrix.
    user_profile = csr_matrix(
        user_profile
    )

    content_scores = cosine_similarity(
        user_profile,
        content_matrix
    ).flatten()

    # Exclude movies the user already rated.
    watched_movies = set(
        user_ratings["movieId"]
    )

    for movie_id in watched_movies:

        if movie_id in movie_to_index:

            content_scores[
                movie_to_index[movie_id]
            ] = -np.inf

    ranked_indices = np.argsort(
        content_scores
    )[::-1][:top_k]

    return [
        movies.iloc[index]["movieId"]
        for index in ranked_indices
        if np.isfinite(
            content_scores[index]
        )
    ]


# ============================================================
# 10. CALCULATE RECOMMENDATION METRICS
# ============================================================

def calculate_metrics(
    recommended_movies,
    relevant_movies,
    top_k=10
):

    recommended_movies = set(
        recommended_movies[:top_k]
    )

    relevant_movies = set(
        relevant_movies
    )

    hits = (
        recommended_movies
        & relevant_movies
    )

    precision = (
        len(hits)
        / top_k
    )

    recall = (
        len(hits)
        / len(relevant_movies)
        if relevant_movies
        else 0
    )

    hit_rate = (
        1
        if len(hits) > 0
        else 0
    )

    return {
        "precision": precision,
        "recall": recall,
        "hit_rate": hit_rate
    }


# ============================================================
# 11. EVALUATE RECOMMENDATION SYSTEMS
# ============================================================

def evaluate_models(
    movies,
    train_ratings,
    test_ratings
):

    print("\nPreparing evaluation models...")

    movies = calculate_popularity(
        movies,
        train_ratings
    )

    (
        rating_matrix,
        movie_ids,
        user_ids,
        movie_to_index,
        user_to_index
    ) = build_rating_matrix(
        movies,
        train_ratings
    )

    content_matrix = build_content_matrix(
        movies
    )

    # Only evaluate users who have training ratings.
    test_users = test_ratings[
        "userId"
    ].unique()

    test_users = [
        user_id
        for user_id in test_users
        if user_id in user_to_index
    ]

    # Sample users to reduce runtime.
    if len(test_users) > MAX_EVALUATION_USERS:

        rng = np.random.default_rng(
            RANDOM_STATE
        )

        test_users = rng.choice(
            test_users,
            size=MAX_EVALUATION_USERS,
            replace=False
        )

    print(
        f"\nEvaluating "
        f"{len(test_users):,} users..."
    )

    model_results = {
        "Popularity": [],
        "Collaborative": [],
        "Content-Based": []
    }

    # --------------------------------------------------------
    # EVALUATE EACH USER
    # --------------------------------------------------------

    for counter, user_id in enumerate(
        test_users,
        start=1
    ):

        # Movies the user rated in the test dataset.
        user_test_ratings = test_ratings[
            test_ratings["userId"] == user_id
        ]

        # Only ratings >= threshold are relevant.
        relevant_movies = user_test_ratings[
            user_test_ratings["rating"]
            >= RELEVANCE_THRESHOLD
        ]["movieId"].tolist()

        # Skip users without positive test ratings.
        if not relevant_movies:

            continue

        # ----------------------------------------------------
        # A. POPULARITY
        # ----------------------------------------------------

        popularity_recommendations = (
            recommend_popularity(
                user_id,
                movies,
                train_ratings,
                TOP_K
            )
        )

        popularity_metrics = (
            calculate_metrics(
                popularity_recommendations,
                relevant_movies,
                TOP_K
            )
        )

        model_results[
            "Popularity"
        ].append(
            popularity_metrics
        )

        # ----------------------------------------------------
        # B. COLLABORATIVE
        # ----------------------------------------------------

        collaborative_recommendations = (
            recommend_collaborative(
                user_id,
                rating_matrix,
                movie_ids,
                user_to_index,
                train_ratings,
                TOP_K
            )
        )

        collaborative_metrics = (
            calculate_metrics(
                collaborative_recommendations,
                relevant_movies,
                TOP_K
            )
        )

        model_results[
            "Collaborative"
        ].append(
            collaborative_metrics
        )

        # ----------------------------------------------------
        # C. CONTENT-BASED
        # ----------------------------------------------------

        content_recommendations = (
            recommend_content(
                user_id,
                movies,
                train_ratings,
                content_matrix,
                movie_to_index,
                TOP_K
            )
        )

        content_metrics = (
            calculate_metrics(
                content_recommendations,
                relevant_movies,
                TOP_K
            )
        )

        model_results[
            "Content-Based"
        ].append(
            content_metrics
        )

        if counter % 25 == 0:

            print(
                f"Evaluated users: "
                f"{counter:,}/{len(test_users):,}",
                end="\r"
            )

    print("\nEvaluation completed.")

    # --------------------------------------------------------
    # 12. CALCULATE FINAL RESULTS
    # --------------------------------------------------------

    results = []

    for model_name, metrics_list in (
        model_results.items()
    ):

        if not metrics_list:

            continue

        average_precision = np.mean(
            [
                metrics["precision"]
                for metrics in metrics_list
            ]
        )

        average_recall = np.mean(
            [
                metrics["recall"]
                for metrics in metrics_list
            ]
        )

        average_hit_rate = np.mean(
            [
                metrics["hit_rate"]
                for metrics in metrics_list
            ]
        )

        results.append(
            {
                "Model": model_name,
                "Precision@10": average_precision,
                "Recall@10": average_recall,
                "Hit Rate@10": average_hit_rate,
                "Evaluated Users": len(metrics_list)
            }
        )

    results_df = pd.DataFrame(
        results
    )

    results_df = results_df.sort_values(
        by="Precision@10",
        ascending=False
    )

    return results_df


# ============================================================
# 13. DISPLAY RESULTS
# ============================================================

def display_results(results):

    print("\n" + "=" * 80)
    print("RECOMMENDATION MODEL EVALUATION")
    print("=" * 80)

    print(
        results.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}"
        )
    )

    print("\nMetric explanations:")

    print(
        "Precision@10: Percentage of top 10 "
        "recommendations that were relevant."
    )

    print(
        "Recall@10: Percentage of relevant "
        "movies successfully recommended."
    )

    print(
        "Hit Rate@10: Percentage of users "
        "who received at least one relevant recommendation."
    )


# ============================================================
# 14. SAVE RESULTS
# ============================================================

def save_results(results):

    print("\nSaving evaluation results...")

    results.to_csv(
        RESULTS_PATH,
        index=False
    )

    print(
        f"Results saved to: {RESULTS_PATH}"
    )


# ============================================================
# 15. MAIN APPLICATION
# ============================================================

def main():

    print("\n" + "=" * 80)
    print("AI MOVIE DISCOVERY ENGINE")
    print("MODEL EVALUATION")
    print("=" * 80)

    movies, ratings = load_data()

    train_ratings, test_ratings = (
        train_test_split_ratings(
            ratings,
            test_fraction=0.20
        )
    )

    results = evaluate_models(
        movies,
        train_ratings,
        test_ratings
    )

    display_results(
        results
    )

    save_results(
        results
    )


if __name__ == "__main__":
    main()
