# 🎬 CineAI — Hybrid Movie Recommendation Engine

**Discover your next favorite movie with Artificial Intelligence.**

CineAI is a Python-based movie recommendation system that combines content-based filtering, collaborative filtering, and popularity-based recommendations to help users discover movies that match their interests.

The application uses a Streamlit frontend, a MovieLens dataset, and The Movie Database (TMDB) API to provide movie information and poster images.

---

## 📌 Project Overview

Finding movies worth watching can be difficult because of the large number of available films.

CineAI addresses this problem by analyzing movie characteristics and user rating patterns to generate personalized and relevant movie recommendations.

The system combines three recommendation approaches:

1. **Content-Based Filtering:** Recommends movies based on similarities in movie information, titles, and genres.
2. **Collaborative Filtering:** Identifies patterns between users and recommends movies based on the preferences of users with similar interests.
3. **Popularity-Based Filtering:** Considers movie ratings and popularity to identify widely appreciated movies.

These approaches are combined into a hybrid recommendation model.

---

## ✨ Features

### 🏠 Home
- Overview of the movie dataset.
- Popular movie collections.
- Highly rated movies.
- Movie statistics.

### 🔎 Discover Movies
- Browse the MovieLens movie collection.
- Filter movies by genre.
- Sort movies by popularity, rating, and release year.
- View movie posters and information.

### 🤖 Movie Recommendations
- Search for a movie.
- Select a movie as a recommendation reference.
- Generate similar movie recommendations.
- Display recommendation scores.

### 👤 User Recommendations
- Select a MovieLens user ID.
- Analyze the user's previous movie ratings.
- Generate recommendations using collaborative filtering and the hybrid model.
- Explore movies that the user may enjoy.

### 🎞️ Movie Search
- Search for movies by title.
- View movie information and available posters.

### ⚙️ Model Management
- View recommendation model information.
- Review the hybrid model weights.
- Retrain the recommendation model.

---

## 🧠 Recommendation Architecture

CineAI combines three recommendation techniques.

| Algorithm | Weight | Purpose |
|---|---:|---|
| Content-Based Filtering | 30% | Movie similarity |
| Collaborative Filtering | 50% | User preference patterns |
| Popularity-Based Filtering | 20% | General movie popularity |

### Hybrid Recommendation Formula

The recommendation score is calculated using a weighted combination:

\[
S_{hybrid} =
0.30S_{content} +
0.50S_{collaborative} +
0.20S_{popularity}
\]

Where:

- \(S_{content}\) represents the content similarity score.
- \(S_{collaborative}\) represents the collaborative filtering score.
- \(S_{popularity}\) represents the popularity score.

The resulting score is used to rank candidate movies.

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Dataset processing |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning and similarity calculations |
| SciPy | Sparse matrix operations |
| Streamlit | Interactive web application |
| Pickle | Model serialization |
| Requests | TMDB API communication |
| TMDB API | Movie posters and metadata |
| MovieLens | Movie and user-rating dataset |

---

## 📂 Project Structure

```text
AI_Movie/
│
├── .streamlit/
│   └── secrets.toml
│
├── frontend/
│   └── app.py
│
├── backend/
│   │
│   ├── data/
│   │   ├── processed_movies.csv
│   │   └── processed_ratings.csv
│   │
│   ├── models/
│   │   └── hybrid_model.pkl
│   │
│   └── script/
│       └── hybrid_recommender.py
│
├── .gitignore
└── README.md
```

---

## 📊 Dataset

CineAI uses the MovieLens dataset.

The processed dataset contains approximately:

| Dataset Information | Quantity |
|---|---:|
| Movies | 62,423 |
| Ratings | 25,000,095 |
| Unique Users | 162,541 |

### Movie Dataset

`processed_movies.csv`

Important columns:

- `movieId`
- `title`
- `genres`
- `year`
- `clean_title`
- `genre_text`
- `content_text`
- `average_rating`
- `rating_count`

### Ratings Dataset

`processed_ratings.csv`

Important columns:

- `userId`
- `movieId`
- `rating`

The ratings dataset is used to identify user preferences and build the collaborative recommendation model.

---

## 🎞️ TMDB API Integration

CineAI integrates with The Movie Database (TMDB) API to retrieve movie posters and additional movie information.

TMDB provides:

- Movie poster images.
- Movie backdrops.
- Movie descriptions.
- Release information.

### API Configuration

Create a `.streamlit` folder in the project root.

Inside it, create:

`secrets.toml`

Add your TMDB API key:

```toml
TMDB_API_KEY = "YOUR_TMDB_API_KEY"
```

**Important:** Never upload your API key to a public GitHub repository.

---

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Navigate to the project:

```bash
cd AI_Movie
```

### 2. Install Dependencies

Using Python:

```bash
python -m pip install pandas numpy scipy scikit-learn streamlit requests
```

### 3. Configure TMDB

Create:

```text
.streamlit/secrets.toml
```

Add your API key as described above.

### 4. Prepare the Dataset

Ensure the following files are available:

```text
backend/data/processed_movies.csv
backend/data/processed_ratings.csv
```

### 5. Prepare the Recommendation Model

Ensure the trained model is available at:

```text
backend/models/hybrid_model.pkl
```

If the model needs to be generated, use the model training functionality provided by the backend.

### 6. Run the Application

```bash
python -m streamlit run frontend/app.py
```

The application will be available at:

```text
http://localhost:8501
```

---

## 👤 Understanding User Recommendations

CineAI uses MovieLens user IDs to generate personalized recommendations.

A MovieLens user ID identifies a user in the ratings dataset.

For example:

| User ID | Movie | Rating |
|---|---|---:|
| 1 | Toy Story | 5.0 |
| 1 | Jumanji | 4.0 |
| 1 | The Matrix | 5.0 |
| 2 | The Matrix | 4.5 |

The recommendation engine analyzes these rating patterns to identify movies that a user might enjoy.

The user ID is a dataset identifier, not a CineAI account or login credential.

---

## 🔄 Recommendation Workflow

1. Load the processed MovieLens datasets.
2. Preprocess movie information and user ratings.
3. Generate content-based movie representations.
4. Build the collaborative filtering model.
5. Calculate movie popularity scores.
6. Combine the recommendation approaches.
7. Rank candidate movies.
8. Display recommendations through the Streamlit interface.

---

## 🚀 Future Improvements

Potential future enhancements include:

- Deep learning-based recommendation models.
- Natural language movie search.
- Improved recommendation personalization.
- Movie trailers and additional metadata.
- User accounts and saved watchlists.
- Recommendation explanations.
- Improved cold-start recommendations for new users and movies.
- More advanced evaluation using Precision@K, Recall@K, and NDCG.

---

## 📈 Project Goals

CineAI aims to:

- Improve movie discovery.
- Provide personalized recommendations.
- Combine different recommendation techniques.
- Demonstrate practical machine learning applications.
- Build an interactive movie discovery platform.

---

## 📄 Disclaimer

Movie data and ratings are sourced from MovieLens.

Movie posters and additional movie information are retrieved through the TMDB API.

This product uses the TMDB API but is not endorsed or certified by TMDB.

---

## 👨‍💻 Author

**Samuel Teferi**

CineAI — Hybrid Movie Recommendation Engine

*Powered by Python, Machine Learning, MovieLens, and TMDB.*
