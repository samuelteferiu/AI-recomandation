
from pathlib import Path
import re
import joblib
import pandas as pd

from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

MOVIES_FILE = DATA_DIR / "processed_movies.csv"

TITLE_VECTORIZER_FILE = MODELS_DIR / "title_vectorizer.pkl"
GENRE_VECTORIZER_FILE = MODELS_DIR / "genre_vectorizer.pkl"
MATRIX_FILE = MODELS_DIR / "movie_vectors.pkl"

RESULTS_PER_PAGE = 10


print("=" * 65)
print("AI MOVIE DISCOVERY - CONTENT-BASED RECOMMENDATION SYSTEM")
print("=" * 65)


# ==========================================
# 2. LOAD AND VALIDATE MOVIE DATA
# ==========================================

if not MOVIES_FILE.exists():
    raise FileNotFoundError(
        "processed_movies.csv not found. Run preprocess.py first."
    )

MODELS_DIR.mkdir(parents=True, exist_ok=True)

movies = pd.read_csv(MOVIES_FILE)

required_columns = [
    "movieId",
    "title",
    "genres"
]

for column in required_columns:
    if column not in movies.columns:
        raise ValueError(
            f"Required column missing: {column}"
        )

movies = movies.dropna(subset=["title"]).copy()

movies["title"] = (
    movies["title"]
    .astype(str)
    .str.strip()
)

movies["genres"] = (
    movies["genres"]
    .fillna("")
    .astype(str)
)

movies = movies.drop_duplicates(
    subset=["movieId"]
).reset_index(drop=True)


# ==========================================
# 3. EXTRACT ALL AVAILABLE GENRES
# ==========================================

def get_available_genres():

    available_genres = set()

    for genre_list in movies["genres"]:

        for genre in genre_list.split("|"):

            genre = genre.strip()

            if (
                genre
                and genre.casefold() != "(no genres listed)"
            ):
                available_genres.add(genre)

    return sorted(
        available_genres,
        key=str.casefold
    )


AVAILABLE_GENRES = get_available_genres()


# ==========================================
# 4. PREPARE MOVIE FEATURES
# ==========================================

print("\nPREPARING MOVIE FEATURES")
print("-" * 65)

title_text = movies["title"]

genre_text = movies["genres"].str.replace(
    "|",
    " ",
    regex=False
)

title_vectorizer = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1, 2),
    max_features=30000,
    min_df=1,
    sublinear_tf=True
)

title_matrix = title_vectorizer.fit_transform(
    title_text
)

genre_vectorizer = TfidfVectorizer(
    token_pattern=r"(?u)\b[\w-]+\b",
    ngram_range=(1, 1),
    min_df=1
)

genre_matrix = genre_vectorizer.fit_transform(
    genre_text
)

weighted_title_matrix = title_matrix * 0.7
weighted_genre_matrix = genre_matrix * 2.5

movie_vectors = hstack(
    [
        weighted_title_matrix,
        weighted_genre_matrix
    ]
).tocsr()


# ==========================================
# 5. SAVE TRAINED MODELS
# ==========================================

joblib.dump(
    title_vectorizer,
    TITLE_VECTORIZER_FILE
)

joblib.dump(
    genre_vectorizer,
    GENRE_VECTORIZER_FILE
)

joblib.dump(
    movie_vectors,
    MATRIX_FILE
)

print("Total movies:", len(movies))
print("Available genres:", len(AVAILABLE_GENRES))
print("Title vocabulary:", len(title_vectorizer.vocabulary_))
print("Genre vocabulary:", len(genre_vectorizer.vocabulary_))
print("Movie matrix shape:", movie_vectors.shape)

print("\nModels saved successfully!")


# ==========================================
# 6. FIND MOVIES BY TITLE
# ==========================================

def find_movie(movie_title):

    search_title = movie_title.strip().casefold()

    if not search_title:
        return None

    exact_matches = movies[
        movies["title"].str.casefold() == search_title
    ]

    if not exact_matches.empty:
        return int(exact_matches.index[0])

    if "clean_title" in movies.columns:

        clean_matches = movies[
            movies["clean_title"]
            .fillna("")
            .astype(str)
            .str.casefold() == search_title
        ]

        if not clean_matches.empty:
            return int(clean_matches.index[0])

    partial_matches = movies[
        movies["title"]
        .str.casefold()
        .str.contains(
            re.escape(search_title),
            regex=True
        )
    ]

    if not partial_matches.empty:

        print("\nPOSSIBLE MOVIE MATCHES")
        print("-" * 65)

        for index, row in partial_matches.head(10).iterrows():
            print(f"{index}: {row['title']}")

        try:

            selected_index = int(
                input("\nEnter the movie number to select: ")
            )

            if selected_index in partial_matches.index:
                return selected_index

        except ValueError:
            print("Invalid movie selection.")

    return None


# ==========================================
# 7. PAGINATION STATE
# ==========================================

pagination_state = {
    "key": None,
    "offset": 0
}


def get_next_page(results, search_key, top_n=RESULTS_PER_PAGE):

    global pagination_state

    # Reset when a new search is selected
    if pagination_state["key"] != search_key:

        pagination_state["key"] = search_key
        pagination_state["offset"] = 0

    start = pagination_state["offset"]
    end = start + top_n

    page = results.iloc[start:end].copy()

    if page.empty:

        print("\nNo more recommendations available.")
        print("You have reached the end of the results.")

        return pd.DataFrame()

    pagination_state["offset"] = end

    total_results = len(results)
    displayed_end = min(end, total_results)

    print("\nRECOMMENDATION PAGE")
    print("-" * 65)

    print(
        f"Showing movies {start + 1}-{displayed_end} "
        f"of {total_results}"
    )

    return page.reset_index(drop=True)


def reset_pagination():

    global pagination_state

    pagination_state = {
        "key": None,
        "offset": 0
    }


# ==========================================
# 8. MOVIE-BASED RECOMMENDATIONS
# ==========================================

def recommend_by_movie(movie_title, top_n=RESULTS_PER_PAGE):

    movie_index = find_movie(movie_title)

    if movie_index is None:
        print(f"\nMovie not found: {movie_title}")
        return pd.DataFrame()

    selected_movie_id = movies.iloc[movie_index]["movieId"]

    search_key = (
        "movie",
        selected_movie_id
    )

    selected_vector = movie_vectors[movie_index]

    similarity_scores = cosine_similarity(
        selected_vector,
        movie_vectors
    ).flatten()

    similarity_scores[movie_index] = -1

    recommended_indices = (
        similarity_scores.argsort()[::-1]
    )

    recommendations = movies.iloc[
        recommended_indices
    ].copy()

    recommendations["similarity_score"] = (
        similarity_scores[recommended_indices]
    )

    recommendations = recommendations[
        recommendations["similarity_score"] >= 0
    ].copy()

    page = get_next_page(
        recommendations,
        search_key,
        top_n
    )

    return format_results(page)


# ==========================================
# 9. GENRE-BASED RECOMMENDATIONS
# ==========================================

def recommend_by_genre(selected_genres, top_n=RESULTS_PER_PAGE):

    if not selected_genres:
        return pd.DataFrame()

    normalized_genres = sorted(
        [genre.casefold() for genre in selected_genres]
    )

    search_key = (
        "genre",
        tuple(normalized_genres)
    )

    def matches_selected_genres(movie_genres):

        movie_genres = [
            genre.strip().casefold()
            for genre in movie_genres.split("|")
        ]

        return all(
            genre in movie_genres
            for genre in normalized_genres
        )

    genre_movies = movies[
        movies["genres"].apply(matches_selected_genres)
    ].copy()

    if genre_movies.empty:

        print("\nNo movies found for the selected genres.")

        return pd.DataFrame()

    if "average_rating" in genre_movies.columns:

        genre_movies["average_rating"] = pd.to_numeric(
            genre_movies["average_rating"],
            errors="coerce"
        )

        if "rating_count" in genre_movies.columns:

            genre_movies["rating_count"] = pd.to_numeric(
                genre_movies["rating_count"],
                errors="coerce"
            ).fillna(0)

        else:
            genre_movies["rating_count"] = 0

        global_mean = pd.to_numeric(
            movies["average_rating"],
            errors="coerce"
        ).mean()

        if pd.isna(global_mean):
            global_mean = 3.0

        minimum_votes = 50

        genre_movies["average_rating"] = (
            genre_movies["average_rating"].fillna(global_mean)
        )

        genre_movies["ranking_score"] = (
            (
                genre_movies["rating_count"] /
                (genre_movies["rating_count"] + minimum_votes)
            ) * genre_movies["average_rating"]
            +
            (
                minimum_votes /
                (genre_movies["rating_count"] + minimum_votes)
            ) * global_mean
        )

        genre_movies = genre_movies.sort_values(
            by=["ranking_score", "rating_count", "title"],
            ascending=[False, False, True]
        )

    else:

        genre_movies["rating_count"] = 0

        genre_movies = genre_movies.sort_values(
            by="title"
        )

    page = get_next_page(
        genre_movies,
        search_key,
        top_n
    )

    return format_results(page)


# ==========================================
# 10. FORMAT RECOMMENDATION RESULTS
# ==========================================

def format_results(results):

    if results.empty:
        return pd.DataFrame()

    display_columns = [
        "movieId",
        "title",
        "genres"
    ]

    optional_columns = [
        "average_rating",
        "rating_count",
        "similarity_score",
        "ranking_score"
    ]

    for column in optional_columns:

        if column in results.columns:
            display_columns.append(column)

    return results[
        display_columns
    ].reset_index(drop=True)


# ==========================================
# 11. DISPLAY ALL AVAILABLE GENRES
# ==========================================

def display_genres():

    print("\nALL AVAILABLE MOVIE GENRES")
    print("=" * 65)

    print(f"Total genres found: {len(AVAILABLE_GENRES)}\n")

    for index, genre in enumerate(
        AVAILABLE_GENRES,
        start=1
    ):

        print(f"{index:2}. {genre}")

    print("=" * 65)


# ==========================================
# 12. GENRE SELECTION
# ==========================================

def select_genres():

    display_genres()

    print("\nGENRE SELECTION")
    print("-" * 65)

    print("Select one genre using its number.")
    print("You can also select multiple genres.")
    print("Example: 1, 3, 5")
    print("Enter 0 to go back.")

    selection = input(
        "\nSelect genre number(s): "
    ).strip()

    if selection == "0":
        return None

    try:

        selected_numbers = [
            int(number.strip())
            for number in selection.split(",")
        ]

        if len(selected_numbers) != len(set(selected_numbers)):
            print("Duplicate selections are not allowed.")
            return None

        for number in selected_numbers:

            if number < 1 or number > len(AVAILABLE_GENRES):
                print(f"Invalid genre number: {number}")
                return None

        selected_genres = [
            AVAILABLE_GENRES[number - 1]
            for number in selected_numbers
        ]

        print("\nSELECTED GENRES")

        for genre in selected_genres:
            print("-", genre)

        return selected_genres

    except ValueError:

        print("Please enter valid numbers.")
        return None


# ==========================================
# 13. DISPLAY RESULTS
# ==========================================

def display_recommendations(recommendations):

    if recommendations.empty:

        print("\nNo recommendations available.")

    else:

        print("\nRECOMMENDED MOVIES")
        print("=" * 110)

        print(
            recommendations.to_string(index=False)
        )

        print("=" * 110)


# ==========================================
# 14. MOVIE RECOMMENDATION MENU
# ==========================================

def movie_recommendation_menu():

    current_movie = None

    while True:

        print("\n" + "=" * 65)
        print("MOVIE-BASED RECOMMENDATIONS")
        print("=" * 65)

        if current_movie is not None:
            print("Current movie:", current_movie)

        print("\n1. Search for a movie")
        print("2. Get next 10 recommendations")
        print("3. Search for another movie")
        print("4. Back to main menu")

        choice = input(
            "\nSelect an option (1-4): "
        ).strip()

        if choice == "1" or choice == "3":

            movie_title = input(
                "\nEnter a movie title: "
            ).strip()

            if not movie_title:
                print("Movie title cannot be empty.")
                continue

            movie_index = find_movie(movie_title)

            if movie_index is None:
                print("Movie not found.")
                continue

            current_movie = movies.iloc[movie_index]["title"]

            # Reset pagination for a newly selected movie
            reset_pagination()

            recommendations = recommend_by_movie(
                current_movie
            )

            display_recommendations(recommendations)

        elif choice == "2":

            if current_movie is None:
                print("\nSearch for a movie first.")
                continue

            recommendations = recommend_by_movie(
                current_movie
            )

            display_recommendations(recommendations)

        elif choice == "4":

            reset_pagination()
            break

        else:

            print("\nInvalid option. Choose 1, 2, 3, or 4.")


# ==========================================
# 15. GENRE RECOMMENDATION MENU
# ==========================================

def genre_recommendation_menu():

    current_genres = None

    while True:

        print("\n" + "=" * 65)
        print("GENRE-BASED RECOMMENDATIONS")
        print("=" * 65)

        if current_genres is not None:
            print("Current genres:", ", ".join(current_genres))

        print("\n1. Select genre(s)")
        print("2. Get next 10 recommendations")
        print("3. Select different genre(s)")
        print("4. View all available genres")
        print("5. Back to main menu")

        choice = input(
            "\nSelect an option (1-5): "
        ).strip()

        if choice == "1" or choice == "3":

            selected_genres = select_genres()

            if selected_genres is None:
                continue

            current_genres = selected_genres

            # Reset pagination for new genre selection
            reset_pagination()

            recommendations = recommend_by_genre(
                current_genres
            )

            display_recommendations(recommendations)

        elif choice == "2":

            if current_genres is None:
                print("\nSelect a genre first.")
                continue

            recommendations = recommend_by_genre(
                current_genres
            )

            display_recommendations(recommendations)

        elif choice == "4":

            display_genres()

        elif choice == "5":

            reset_pagination()
            break

        else:

            print("\nInvalid option. Choose 1, 2, 3, 4, or 5.")


# ==========================================
# 16. MAIN APPLICATION MENU
# ==========================================

def main():

    while True:

        print("\n" + "=" * 65)
        print("AI MOVIE DISCOVERY SYSTEM")
        print("=" * 65)

        print("\n1. Movie-based recommendations")
        print("2. Genre-based recommendations")
        print("3. View all available genres")
        print("4. Exit")

        choice = input(
            "\nSelect an option (1-4): "
        ).strip()

        if choice == "1":

            movie_recommendation_menu()

        elif choice == "2":

            genre_recommendation_menu()

        elif choice == "3":

            display_genres()

        elif choice == "4":

            print("\nThank you for using AI Movie Discovery!")
            break

        else:

            print("\nInvalid option. Choose 1, 2, 3, or 4.")


# ==========================================
# 17. RUN APPLICATION
# ==========================================

if __name__ == "__main__":
    main()
