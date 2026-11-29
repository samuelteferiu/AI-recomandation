"""
AI MOVIE DISCOVERY ENGINE
HYBRID RECOMMENDATION SYSTEM
"""
import os
import pickle
import warnings

import numpy as np
import pandas as pd

from scipy.sparse import csr_matrix

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

warnings.filterwarnings("ignore")


# ============================================================
# 1. PATH CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")

MOVIES_PATH = os.path.join(DATA_DIR, "processed_movies.csv")
RATINGS_PATH = os.path.join(DATA_DIR, "processed_ratings.csv")

MODEL_PATH = os.path.join(MODEL_DIR, "hybrid_model.pkl")

os.makedirs(MODEL_DIR, exist_ok=True)


# ============================================================
# 2. HYBRID MODEL CONFIGURATION
# ============================================================

CONTENT_WEIGHT = 0.30
COLLABORATIVE_WEIGHT = 0.50
POPULARITY_WEIGHT = 0.20

MIN_RATINGS_FOR_POPULARITY = 20

RECOMMENDATION_COUNT = 10

CHUNK_SIZE = 5000


# ============================================================
# 3. LOAD DATA
# ============================================================

def load_data():

    print("=" * 70)
    print("AI MOVIE DISCOVERY ENGINE")
    print("HYBRID RECOMMENDATION SYSTEM")
    print("=" * 70)

    print("\nLoading processed movie data...")

    if not os.path.exists(MOVIES_PATH):
        raise FileNotFoundError(
            f"Movie dataset not found:\n{MOVIES_PATH}"
        )

    if not os.path.exists(RATINGS_PATH):
        raise FileNotFoundError(
            f"Rating dataset not found:\n{RATINGS_PATH}"
        )

    movies = pd.read_csv(MOVIES_PATH)

    ratings = pd.read_csv(RATINGS_PATH)

    print(f"Movies loaded: {len(movies):,}")
    print(f"Ratings loaded: {len(ratings):,}")

    return movies, ratings


# ============================================================
# 4. PREPROCESS MOVIE DATA
# ============================================================

def preprocess_movies(movies):

    print("\nPreprocessing movie data...")

    movies = movies.copy()

    movies = movies.drop_duplicates(subset="movieId")

    movies["movieId"] = pd.to_numeric(
        movies["movieId"],
        errors="coerce"
    )

    movies = movies.dropna(subset=["movieId"])

    movies["movieId"] = movies["movieId"].astype(int)

    required_columns = [
        "title",
        "genres"
    ]

    for column in required_columns:

        if column not in movies.columns:

            movies[column] = ""

    movies["title"] = movies["title"].fillna("").astype(str)

    movies["genres"] = movies["genres"].fillna("").astype(str)

    if "clean_title" not in movies.columns:

        movies["clean_title"] = (
            movies["title"]
            .str.lower()
            .str.replace(r"[^a-zA-Z0-9\s]", " ", regex=True)
            .str.replace(r"\s+", " ", regex=True)
            .str.strip()
        )

    else:

        movies["clean_title"] = (
            movies["clean_title"]
            .fillna("")
            .astype(str)
        )

    if "genre_text" not in movies.columns:

        movies["genre_text"] = (
            movies["genres"]
            .str.replace("|", " ", regex=False)
            .str.replace("-", " ", regex=False)
        )

    else:

        movies["genre_text"] = (
            movies["genre_text"]
            .fillna("")
            .astype(str)
        )

    if "content_text" not in movies.columns:

        movies["content_text"] = (
            movies["clean_title"]
            + " "
            + movies["genre_text"]
        )

    else:

        movies["content_text"] = (
            movies["content_text"]
            .fillna("")
            .astype(str)
        )

    if "average_rating" not in movies.columns:

        movies["average_rating"] = 0.0

    if "rating_count" not in movies.columns:

        movies["rating_count"] = 0

    movies["average_rating"] = pd.to_numeric(
        movies["average_rating"],
        errors="coerce"
    ).fillna(0)

    movies["rating_count"] = pd.to_numeric(
        movies["rating_count"],
        errors="coerce"
    ).fillna(0)

    movies["rating_count"] = movies["rating_count"].astype(int)

    movies = movies.reset_index(drop=True)

    print(f"Processed movies: {len(movies):,}")

    return movies


# ============================================================
# 5. PREPROCESS RATINGS
# ============================================================

def preprocess_ratings(ratings):

    print("\nPreprocessing rating data...")

    ratings = ratings.copy()

    required_columns = [
        "userId",
        "movieId",
        "rating"
    ]

    for column in required_columns:

        if column not in ratings.columns:

            raise ValueError(
                f"Missing required rating column: {column}"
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

    ratings = ratings.dropna(
        subset=["userId", "movieId", "rating"]
    )

    ratings["userId"] = ratings["userId"].astype(int)

    ratings["movieId"] = ratings["movieId"].astype(int)

    ratings = ratings.drop_duplicates(
        subset=["userId", "movieId"]
    )

    ratings = ratings.reset_index(drop=True)

    print(f"Processed ratings: {len(ratings):,}")

    return ratings


# ============================================================
# 6. CREATE CONTENT-BASED VECTORS
# ============================================================

def create_content_model(movies):

    print("\nCreating content-based model...")

    title_vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=50000,
        ngram_range=(1, 2)
    )

    title_vectors = title_vectorizer.fit_transform(
        movies["clean_title"]
    )

    genre_vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=10000,
        ngram_range=(1, 2)
    )

    genre_vectors = genre_vectorizer.fit_transform(
        movies["genre_text"]
    )

    content_vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=100000,
        ngram_range=(1, 2)
    )

    content_vectors = content_vectorizer.fit_transform(
        movies["content_text"]
    )

    print("Title vectors:", title_vectors.shape)

    print("Genre vectors:", genre_vectors.shape)

    print("Content vectors:", content_vectors.shape)

    return {
        "title_vectorizer": title_vectorizer,
        "title_vectors": title_vectors,

        "genre_vectorizer": genre_vectorizer,
        "genre_vectors": genre_vectors,

        "content_vectorizer": content_vectorizer,
        "content_vectors": content_vectors
    }


# ============================================================
# 7. CREATE COLLABORATIVE FILTERING MODEL
# ============================================================

def create_collaborative_model(ratings, movies):

    print("\nCreating collaborative filtering model...")

    valid_movie_ids = set(
        movies["movieId"].values
    )

    ratings = ratings[
        ratings["movieId"].isin(valid_movie_ids)
    ].copy()

    user_ids = ratings["userId"].unique()

    movie_ids = movies["movieId"].values

    user_to_index = {
        user_id: index
        for index, user_id in enumerate(user_ids)
    }

    movie_to_index = {
        movie_id: index
        for index, movie_id in enumerate(movie_ids)
    }

    ratings["user_index"] = ratings["userId"].map(
        user_to_index
    )

    ratings["movie_index"] = ratings["movieId"].map(
        movie_to_index
    )

    user_movie_matrix = csr_matrix(
        (
            ratings["rating"].values,
            (
                ratings["user_index"].values,
                ratings["movie_index"].values
            )
        ),
        shape=(
            len(user_ids),
            len(movie_ids)
        ),
        dtype=np.float32
    )

    print("User-movie matrix:", user_movie_matrix.shape)

    print("Non-zero ratings:", user_movie_matrix.nnz)

    return {
        "user_movie_matrix": user_movie_matrix,

        "user_ids": user_ids,

        "user_to_index": user_to_index,

        "movie_to_index": movie_to_index,

        "movie_ids": movie_ids
    }


# ============================================================
# 8. CALCULATE POPULARITY SCORES
# ============================================================

def calculate_popularity(movies):

    print("\nCalculating popularity scores...")

    movies = movies.copy()

    C = movies["average_rating"].mean()

    m = MIN_RATINGS_FOR_POPULARITY

    movies["popularity_score"] = (

        (movies["rating_count"] / (
            movies["rating_count"] + m
        ))

        * movies["average_rating"]

        +

        (m / (
            movies["rating_count"] + m
        ))

        * C
    )

    return movies["popularity_score"].values


# ============================================================
# 9. NORMALIZE SCORES
# ============================================================

def normalize_scores(scores):

    scores = np.asarray(
        scores,
        dtype=np.float32
    )

    scores = np.nan_to_num(
        scores,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    if len(scores) == 0:

        return scores

    minimum = scores.min()

    maximum = scores.max()

    if maximum == minimum:

        return np.zeros_like(scores)

    return (
        (scores - minimum)
        /
        (maximum - minimum)
    )


# ============================================================
# 10. BUILD AND SAVE HYBRID MODEL
# ============================================================

def train_hybrid_model():

    movies, ratings = load_data()

    movies = preprocess_movies(movies)

    ratings = preprocess_ratings(ratings)

    content_model = create_content_model(movies)

    collaborative_model = create_collaborative_model(
        ratings,
        movies
    )

    popularity_scores = calculate_popularity(movies)

    popularity_scores = normalize_scores(
        popularity_scores
    )

    model = {

        "movies": movies,

        "ratings": ratings,

        "content_model": content_model,

        "collaborative_model": collaborative_model,

        "popularity_scores": popularity_scores,

        "weights": {
            "content": CONTENT_WEIGHT,
            "collaborative": COLLABORATIVE_WEIGHT,
            "popularity": POPULARITY_WEIGHT
        }
    }

    print("\nSaving hybrid model...")

    temporary_model_path = MODEL_PATH + ".tmp"

    with open(temporary_model_path, "wb") as file:

        pickle.dump(
            model,
            file,
            protocol=pickle.HIGHEST_PROTOCOL
        )

    os.replace(
        temporary_model_path,
        MODEL_PATH
    )

    print("\nHybrid model saved successfully!")

    print(MODEL_PATH)

    return model


# ============================================================
# 11. LOAD HYBRID MODEL
# ============================================================

def load_hybrid_model():

    def model_is_valid(model):

        required_keys = {
            "movies",
            "ratings",
            "content_model",
            "collaborative_model",
            "popularity_scores",
            "weights"
        }

        if not isinstance(model, dict):

            return False

        if not required_keys.issubset(model.keys()):

            return False

        content_model = model.get("content_model")

        collaborative_model = model.get("collaborative_model")

        if not isinstance(content_model, dict):

            return False

        if not isinstance(collaborative_model, dict):

            return False

        if "content_vectors" not in content_model:

            return False

        if "user_movie_matrix" not in collaborative_model:

            return False

        if "movie_to_index" not in collaborative_model:

            return False

        if "user_to_index" not in collaborative_model:

            return False

        return True

    def train_and_return():

        print("\nTraining a new hybrid model...")

        return train_hybrid_model()

    if not os.path.exists(MODEL_PATH):

        print("\nHybrid model does not exist.")

        return train_and_return()

    print("\nLoading hybrid model...")

    try:

        with open(MODEL_PATH, "rb") as check_file:

            header = check_file.read(200)

        if header.startswith(
            b"version https://git-lfs.github.com/spec/v1"
        ):

            print("\nThe model file is a Git LFS pointer.")

            print("A new model will be trained locally.")

            return train_and_return()

        if not header:

            print("\nThe hybrid model file is empty.")

            return train_and_return()

    except OSError as error:

        print(f"\nUnable to read model file: {error}")

        return train_and_return()

    try:

        with open(MODEL_PATH, "rb") as file:

            model = pickle.load(file)

        if not model_is_valid(model):

            print("\nThe saved hybrid model has an invalid structure.")

            return train_and_return()

        print("Hybrid model loaded successfully!")

        return model

    except (
        pickle.UnpicklingError,
        EOFError,
        ValueError,
        AttributeError,
        ImportError,
        ModuleNotFoundError
    ) as error:

        print("\nThe saved hybrid model is corrupted or incompatible.")

        print(f"Details: {error}")

        print("Rebuilding the model from processed datasets...")

        return train_and_return()

    except Exception as error:

        print("\nUnexpected error while loading the hybrid model.")

        print(f"Details: {error}")

        print("Rebuilding the model...")

        return train_and_return()


# ============================================================
# 12. GET MOVIE INFORMATION
# ============================================================

def get_movie_info(model, movie_id):

    movies = model["movies"]

    movie = movies[
        movies["movieId"] == movie_id
    ]

    if movie.empty:

        return None

    return movie.iloc[0]


# ============================================================
# 13. SEARCH FOR MOVIES
# ============================================================

def search_movies(model, query, limit=20):

    movies = model["movies"]

    query = query.lower().strip()

    if not query:

        return movies.head(limit)

    results = movies[
        movies["title"]
        .str.lower()
        .str.contains(
            query,
            regex=False,
            na=False
        )
    ]

    return results.head(limit)


# ============================================================
# 14. RECOMMEND MOVIES BASED ON A MOVIE
# ============================================================

def recommend_for_movie(
    model,
    movie_id,
    top_n=RECOMMENDATION_COUNT
):

    movies = model["movies"]

    content_vectors = model[
        "content_model"
    ]["content_vectors"]

    popularity_scores = model[
        "popularity_scores"
    ]

    movie_to_index = model[
        "collaborative_model"
    ]["movie_to_index"]

    if movie_id not in movie_to_index:

        print("Movie ID not found.")

        return pd.DataFrame()

    movie_index = movie_to_index[movie_id]

    selected_movie_vector = content_vectors[
        movie_index
    ]

    content_scores = cosine_similarity(
        selected_movie_vector,
        content_vectors
    ).flatten()

    content_scores = normalize_scores(
        content_scores
    )

    final_scores = (

        CONTENT_WEIGHT * content_scores

        +

        POPULARITY_WEIGHT * popularity_scores
    )

    final_scores[movie_index] = -1

    recommended_indices = np.argsort(
        final_scores
    )[::-1][:top_n]

    recommendations = movies.iloc[
        recommended_indices
    ].copy()

    recommendations["content_score"] = (
        content_scores[recommended_indices]
    )

    recommendations["popularity_score"] = (
        popularity_scores[recommended_indices]
    )

    recommendations["hybrid_score"] = (
        final_scores[recommended_indices]
    )

    recommendations = recommendations.sort_values(
        "hybrid_score",
        ascending=False
    )

    return recommendations


# ============================================================
# 15. CONTENT PROFILE FOR A USER
# ============================================================

def create_user_content_profile(
    model,
    user_id
):

    movies = model["movies"]

    ratings = model["ratings"]

    content_vectors = model[
        "content_model"
    ]["content_vectors"]

    movie_to_index = model[
        "collaborative_model"
    ]["movie_to_index"]

    user_ratings = ratings[
        ratings["userId"] == user_id
    ]

    if user_ratings.empty:

        return None, None, None

    valid_ratings = user_ratings[
        user_ratings["movieId"].isin(
            movie_to_index
        )
    ]

    if valid_ratings.empty:

        return None, None, None

    valid_watched_indices = np.array(
        [
            movie_to_index[movie_id]
            for movie_id in valid_ratings["movieId"]
        ],
        dtype=int
    )

    valid_watched_ratings = np.asarray(
        valid_ratings["rating"].values,
        dtype=np.float32
    )

    user_average = np.mean(
        valid_watched_ratings
    )

    rating_weights = (
        valid_watched_ratings - user_average
    )

    content_profile = (

        content_vectors[
            valid_watched_indices
        ]

        .multiply(
            rating_weights.reshape(-1, 1)
        )

        .sum(axis=0)
    )

    content_profile = np.asarray(
        content_profile,
        dtype=np.float32
    ).reshape(1, -1)

    content_scores = cosine_similarity(
        content_profile,
        content_vectors
    ).flatten()

    content_scores = normalize_scores(
        content_scores
    )

    watched_movie_ids = set(
        valid_ratings["movieId"].values
    )

    return (
        content_scores,
        watched_movie_ids,
        valid_ratings
    )


# ============================================================
# 16. COLLABORATIVE SCORES FOR A USER
# ============================================================

def calculate_user_collaborative_scores(
    model,
    user_id
):

    collaborative_model = model[
        "collaborative_model"
    ]

    user_movie_matrix = collaborative_model[
        "user_movie_matrix"
    ]

    user_to_index = collaborative_model[
        "user_to_index"
    ]

    movie_ids = collaborative_model[
        "movie_ids"
    ]

    if user_id not in user_to_index:

        return None

    target_user_index = user_to_index[
        user_id
    ]

    target_user_vector = user_movie_matrix[
        target_user_index
    ]

    user_similarities = cosine_similarity(
        target_user_vector,
        user_movie_matrix
    ).flatten()

    user_similarities[
        target_user_index
    ] = 0

    top_user_indices = np.argsort(
        user_similarities
    )[::-1][:50]

    top_similarities = user_similarities[
        top_user_indices
    ]

    valid_neighbors = (
        top_similarities > 0
    )

    top_user_indices = top_user_indices[
        valid_neighbors
    ]

    top_similarities = top_similarities[
        valid_neighbors
    ]

    if len(top_user_indices) == 0:

        return np.zeros(
            len(movie_ids),
            dtype=np.float32
        )

    neighbor_ratings = user_movie_matrix[
        top_user_indices
    ]

    weighted_ratings = (
        neighbor_ratings.multiply(
            top_similarities.reshape(-1, 1)
        )
    )

    collaborative_scores = (
        weighted_ratings.sum(axis=0)
    )

    collaborative_scores = np.asarray(
        collaborative_scores,
        dtype=np.float32
    ).flatten()

    collaborative_scores = normalize_scores(
        collaborative_scores
    )

    return collaborative_scores


# ============================================================
# 17. HYBRID USER RECOMMENDATIONS
# ============================================================

def recommend_for_user(
    model,
    user_id,
    top_n=RECOMMENDATION_COUNT
):

    movies = model["movies"]

    popularity_scores = model[
        "popularity_scores"
    ]

    movie_to_index = model[
        "collaborative_model"
    ]["movie_to_index"]

    (
        content_scores,
        watched_movie_ids,
        valid_ratings
    ) = create_user_content_profile(
        model,
        user_id
    )

    if content_scores is None:

        print(
            f"\nUser {user_id} has no valid movie ratings."
        )

        return pd.DataFrame()

    collaborative_scores = (
        calculate_user_collaborative_scores(
            model,
            user_id
        )
    )

    if collaborative_scores is None:

        print(
            f"\nUser {user_id} was not found."
        )

        return pd.DataFrame()

    final_scores = (

        CONTENT_WEIGHT * content_scores

        +

        COLLABORATIVE_WEIGHT * collaborative_scores

        +

        POPULARITY_WEIGHT * popularity_scores
    )

    for movie_id in watched_movie_ids:

        if movie_id in movie_to_index:

            movie_index = movie_to_index[
                movie_id
            ]

            final_scores[movie_index] = -1

    recommended_indices = np.argsort(
        final_scores
    )[::-1][:top_n]

    recommendations = movies.iloc[
        recommended_indices
    ].copy()

    recommendations["content_score"] = (
        content_scores[recommended_indices]
    )

    recommendations["collaborative_score"] = (
        collaborative_scores[
            recommended_indices
        ]
    )

    recommendations["popularity_score"] = (
        popularity_scores[
            recommended_indices
        ]
    )

    recommendations["hybrid_score"] = (
        final_scores[
            recommended_indices
        ]
    )

    recommendations = recommendations.sort_values(
        "hybrid_score",
        ascending=False
    )

    return recommendations


# ============================================================
# 18. DISPLAY MOVIE INFORMATION
# ============================================================

def display_movie(movie):

    print("\n" + "=" * 70)

    print("MOVIE INFORMATION")

    print("=" * 70)

    print(f"Movie ID: {movie['movieId']}")

    print(f"Title: {movie['title']}")

    print(f"Genres: {movie['genres']}")

    if "year" in movie.index:

        print(f"Year: {movie['year']}")

    print(
        f"Average Rating: {movie['average_rating']:.2f}"
    )

    print(
        f"Rating Count: {movie['rating_count']:,}"
    )

    print("=" * 70)


# ============================================================
# 19. DISPLAY RECOMMENDATIONS
# ============================================================

def display_recommendations(
    recommendations,
    recommendation_type
):

    if recommendations.empty:

        print("\nNo recommendations available.")

        return

    print("\n" + "=" * 70)

    print(recommendation_type.upper())

    print("=" * 70)

    for index, movie in enumerate(
        recommendations.itertuples(),
        start=1
    ):

        print(
            f"\n{index}. {movie.title}"
        )

        print(
            f"   Genres: {movie.genres}"
        )

        if hasattr(movie, "year"):

            print(
                f"   Year: {movie.year}"
            )

        print(
            f"   Average Rating: {movie.average_rating:.2f}"
        )

        print(
            f"   Rating Count: {movie.rating_count:,}"
        )

        if hasattr(movie, "content_score"):

            print(
                f"   Content Score: {movie.content_score:.4f}"
            )

        if hasattr(movie, "collaborative_score"):

            print(
                "   Collaborative Score: "
                f"{movie.collaborative_score:.4f}"
            )

        if hasattr(movie, "popularity_score"):

            print(
                "   Popularity Score: "
                f"{movie.popularity_score:.4f}"
            )

        if hasattr(movie, "hybrid_score"):

            print(
                f"   Hybrid Score: {movie.hybrid_score:.4f}"
            )

    print("\n" + "=" * 70)


# ============================================================
# 20. MOVIE RECOMMENDATION MENU
# ============================================================

def movie_recommendation_menu(model):

    print("\n" + "=" * 70)

    print("MOVIE-BASED RECOMMENDATIONS")

    print("=" * 70)

    query = input(
        "\nEnter movie title to search: "
    ).strip()

    search_results = search_movies(
        model,
        query,
        limit=20
    )

    if search_results.empty:

        print("\nNo movies found.")

        return

    print("\nSearch Results:")

    for index, movie in enumerate(
        search_results.itertuples(),
        start=1
    ):

        print(
            f"{index}. {movie.title}"
        )

        print(
            f"   Movie ID: {movie.movieId}"
        )

        print(
            f"   Genres: {movie.genres}"
        )

    try:

        selection = int(
            input(
                "\nSelect a movie number: "
            )
        )

    except ValueError:

        print("\nInvalid selection.")

        return

    if selection < 1 or selection > len(search_results):

        print("\nSelection out of range.")

        return

    selected_movie = search_results.iloc[
        selection - 1
    ]

    movie_id = int(
        selected_movie["movieId"]
    )

    display_movie(
        selected_movie
    )

    print("\nGenerating recommendations...")

    recommendations = recommend_for_movie(
        model,
        movie_id,
        top_n=RECOMMENDATION_COUNT
    )

    display_recommendations(
        recommendations,
        "Recommended Movies"
    )


# ============================================================
# 21. USER RECOMMENDATION MENU
# ============================================================

def user_recommendation_menu(model):

    print("\n" + "=" * 70)

    print("USER-BASED RECOMMENDATIONS")

    print("=" * 70)

    try:

        user_id = int(
            input(
                "\nEnter User ID: "
            )
        )

    except ValueError:

        print("\nInvalid user ID.")

        return

    user_to_index = model[
        "collaborative_model"
    ]["user_to_index"]

    if user_id not in user_to_index:

        print(
            f"\nUser ID {user_id} does not exist."
        )

        return

    print(
        f"\nGenerating recommendations for User {user_id}..."
    )

    recommendations = recommend_for_user(
        model,
        user_id,
        top_n=RECOMMENDATION_COUNT
    )

    display_recommendations(
        recommendations,
        f"Recommendations for User {user_id}"
    )


# ============================================================
# 22. SEARCH MOVIES MENU
# ============================================================

def search_movie_menu(model):

    print("\n" + "=" * 70)

    print("MOVIE SEARCH")

    print("=" * 70)

    query = input(
        "\nEnter movie title: "
    ).strip()

    results = search_movies(
        model,
        query,
        limit=30
    )

    if results.empty:

        print("\nNo movies found.")

        return

    print("\nSearch Results:")

    for index, movie in enumerate(
        results.itertuples(),
        start=1
    ):

        print(
            f"\n{index}. {movie.title}"
        )

        print(
            f"   Movie ID: {movie.movieId}"
        )

        print(
            f"   Genres: {movie.genres}"
        )

        print(
            f"   Average Rating: {movie.average_rating:.2f}"
        )


# ============================================================
# 23. MAIN MENU
# ============================================================

def main():

    model = load_hybrid_model()

    if model is None:

        print("\nModel could not be loaded or trained.")

        print("Check that processed_movies.csv and processed_ratings.csv exist.")

        return

    while True:

        print("\n")

        print("=" * 70)

        print("AI MOVIE DISCOVERY ENGINE")

        print("=" * 70)

        print("\n1. Recommend movies based on a movie")

        print("2. Recommend movies based on a user")

        print("3. Search movies")

        print("4. Retrain hybrid model")

        print("5. Exit")

        print("=" * 70)

        choice = input(
            "\nSelect an option: "
        ).strip()

        if choice == "1":

            movie_recommendation_menu(
                model
            )

        elif choice == "2":

            user_recommendation_menu(
                model
            )

        elif choice == "3":

            search_movie_menu(
                model
            )

        elif choice == "4":

            print(
                "\nRetraining hybrid model..."
            )

            model = train_hybrid_model()

        elif choice == "5":

            print(
                "\nThank you for using AI Movie Discovery Engine!"
            )

            break

        else:

            print(
                "\nInvalid option. Please select 1-5."
            )


# ============================================================
# 24. RUN PROGRAM
# ============================================================

if __name__ == "__main__":

    main()