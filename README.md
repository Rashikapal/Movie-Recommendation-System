# CineMatch: Movie Recommendation System

CineMatch is a complete, beginner-friendly Movie Recommendation System web application built using Python, Flask, Pandas, and Scikit-Learn. The system suggests movies to users based on content similarity, powered by TF-IDF vectorization and Cosine Similarity computations.

---

## Table of Contents
1. [Project Overview](#project-overview)
2. [Problem Statement](#problem-statement)
3. [Objectives](#objectives)
4. [Features](#features)
5. [Technologies Used](#technologies-used)
6. [Dataset Information](#dataset-information)
7. [Machine Learning Explanations](#machine-learning-explanations)
   - [Content-Based Filtering](#1-content-based-filtering)
   - [TF-IDF Vectorization](#2-tf-idf-vectorization)
   - [Cosine Similarity](#3-cosine-similarity)
8. [Recommendation Workflow](#recommendation-workflow)
9. [Project Architecture & Directory Structure](#project-architecture--directory-structure)
10. [Installation & Setup Instructions](#installation--setup-instructions)
11. [Running the Application](#running-the-application)
12. [API Documentation](#api-documentation)
13. [Example Recommendations](#example-recommendations)
14. [Limitations & Future Improvements](#limitations--future-improvements)

---

## Project Overview

CineMatch is a web application that recommends movies similar to a user-selected title. By extracting and analyzing movie characteristics like genres, overview summaries, keywords, main actors, and directors, CineMatch uses natural language processing (NLP) to recommend similar content. The application includes a cinematic dark mode web interface and an interactive statistics dashboard.

---

## Problem Statement

With thousands of movies available across streaming services, users often face "choice paralysis." Selecting what to watch next can be time-consuming. Streaming services solve this with recommendation algorithms, which are often complex and expensive. CineMatch demonstrates how to build a robust, local content-based recommender system using basic, transparent mathematical principles, making it perfect for students learning machine learning.

---

## Objectives

*   **Build a content-based filtering system** using TMDB movie metadata.
*   **Establish a clean web architecture** separating backend computation (Flask) from frontend visualization (HTML/CSS/JS).
*   **Design a premium, cinematic user experience** featuring dark mode styling, responsive components, and an autocomplete search box.
*   **Create an analytics dashboard** with interactive charts illustrating dataset distributions.
*   **Provide clear API endpoints** allowing other clients to retrieve recommendations.

---

## Features

1.  **Autocomplete Movie Search**: Real-time suggestion dropdown as you type, matching only existing movies from the 4,803-movie dataset.
2.  **Staggered Recommendation Display**: View top 5 or 10 recommendations with calculated match percentages, movie metadata, and summaries.
3.  **Detailed Selection Showcase**: Highlights metadata, overview, director, and key cast of the currently queried movie.
4.  **Interactive Analytics Dashboard**: Showcases key metrics and charts displaying genre distributions and movie release patterns over time.
5.  **RESTful API Endpoint**: Exposes a `/recommend` POST endpoint returning machine-readable recommendation results in JSON.
6.  **Responsive Layout**: Fully adaptive cinematic layout optimized for mobile, tablet, and desktop viewports.

---

## Technologies Used

*   **Backend Framework**: Flask (Python 3)
*   **Data Processing**: Pandas, NumPy
*   **Machine Learning**: Scikit-Learn
*   **Visualizations**: Chart.js (Frontend charts), Matplotlib & Seaborn (Backend training plots)
*   **Frontend Technologies**: HTML5, CSS3 (Vanilla CSS with Flex/Grid layouts), JavaScript (ES6+ fetch API)
*   **Data Serialization**: Pickle

---

## Dataset Information

The application trains on the public **TMDb 5000 Movie Dataset** (including `tmdb_5000_movies.csv` and `tmdb_5000_credits.csv`).
Key features extracted from the dataset include:
*   **Title**: The title of the movie (used for search indexing and display).
*   **Genres**: A list of tags classifying the film category (e.g., Action, Sci-Fi).
*   **Overview**: A text summary description of the movie plot.
*   **Keywords**: Focus words highlighting the plot elements (e.g., time travel, superhero).
*   **Cast**: Top 3 actors starring in the film.
*   **Crew**: Used to extract the movie's Director.
*   **Release Date**: Used to extract the release year.

---

## Machine Learning Explanations

### 1. Content-Based Filtering
Unlike collaborative filtering (which recommends items based on what similar *users* liked), **content-based filtering** relies on the properties of the *items* themselves. In our case, the items are movies. If you like movie $A$, the system searches the dataset for movie $B$ that shares the highest resemblance in genres, keywords, overview description, actors, or director.

### 2. TF-IDF Vectorization
Computers cannot understand raw text documents directly, so we must convert word descriptions into numerical vectors. We use **Term Frequency-Inverse Document Frequency (TF-IDF)**:
*   **Term Frequency (TF)**: Measures how frequently a word appears in a specific movie's soup text.
*   **Inverse Document Frequency (IDF)**: Measures how common a word is across all 4,803 movies. Common words like "the", "a", "movie", or "story" are penalized (given very low weight), while unique words like "dinosaur", "gotham", "spacetime", or "agent" are boosted.

This results in a sparse matrix where each movie is represented by a vector of weights corresponding to specific words in the vocabulary.

### 3. Cosine Similarity
To find the similarity between two movies, we calculate the angle between their TF-IDF numerical vectors. We compute the cosine of the angle:

$$\text{Cosine Similarity}(A, B) = \cos(\theta) = \frac{A \cdot B}{\|A\| \|B\|}$$

*   A cosine similarity of **1.0** indicates that the two vectors point in the exact same direction (perfectly similar content).
*   A score of **0.0** indicates that the vectors are perpendicular (no overlapping terms).
*   In the UI, we multiply this value by 100 to represent a **Match Percentage** (e.g. 0.38 similarity is shown as a "38% Match").

---

## Recommendation Workflow

1.  **Read and Merge**: Load movies and credits CSV sheets and merge them on the unique movie ID.
2.  **JSON Extract**: Parse stringified JSON arrays in columns `genres`, `keywords`, `cast`, and `crew` to retrieve python lists.
3.  **Metadata Collapsing**: Collapse spaces in genres, cast names, and director names (e.g., "Johnny Depp" becomes "johnnydepp") to avoid fragmentation during tokenization.
4.  **Soup Generation**: Join description, genres, keywords, cast, and director text to form a single text block ("soup") for each movie.
5.  **Tokenization & TF-IDF Weighting**: Convert the soups into a high-dimensional TF-IDF sparse matrix.
6.  **Similarity Matrix Computation**: Calculate the dot product of normalized vectors to create a pre-computed $4803 \times 4803$ Cosine Similarity matrix.
7.  **Serialize Output**: Save the clean DataFrame, the TF-IDF vectorizer, and the similarity matrix as pickle files (`.pkl`) for Flask.

---

## Project Architecture & Directory Structure

```text
movie-recommendation-system/
│
├── app.py                     # Flask application backend
├── requirements.txt           # Python dependencies listing
├── README.md                  # Complete documentation (this file)
│
├── dataset/                   # Folder holding raw dataset sheets
│   ├── tmdb_5000_movies.csv
│   └── tmdb_5000_credits.csv
│
├── model/                     # Serialized model pickles
│   ├── tfidf_vectorizer.pkl
│   ├── similarity_matrix.pkl
│   └── movie_data.pkl
│
├── training/                  # Python training and download logic
│   └── train_recommender.py
│
├── analysis/                  # Jupyter notebook demonstrating concepts
│   └── movie_analysis.ipynb
│
├── templates/                 # HTML templates
│   └── index.html
│
├── static/                    # Frontend assets
│   ├── css/
│   │   └── style.css          # Dark-mode styles and CSS animations
│   └── js/
│       └── script.js          # Dynamic UI controller (autocompletes, charts)
│
└── visualizations/            # Static charts saved by Python training
    ├── top_genres.png
    └── movies_by_year.png
```

---

## Installation & Setup Instructions

Follow these steps to run the project locally on your machine.

### Prerequisites
Make sure you have Python 3.8+ installed on your system.

### 1. Clone or Extract the Workspace
Navigate to the directory containing the project:
```bash
cd "Movie Recommendation System"
```

### 2. Set Up a Virtual Environment (Optional but Recommended)
Create and activate a virtual environment to manage dependencies cleanly:
```bash
# On Windows
python -m venv venv
venv\Scripts\activate

# On macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
Install all required libraries using the requirements list:
```bash
pip install -r requirements.txt
```

---

## Running the Application

### 1. Train the Recommender (Prepare Data & Models)
Run the training script first. This will automatically download the TMDB 5000 dataset, process the text, and save the similarity models:
```bash
python training/train_recommender.py
```
*Note: Make sure you have an active internet connection so the script can fetch the CSV files from GitHub.*

### 2. Start the Flask Application
Run the main app file to start the development server:
```bash
python app.py
```

### 3. Access the Web App
Open your web browser and navigate to:
**[http://127.0.0.1:5000/](http://127.0.0.1:5000/)**

---

## API Documentation

The CineMatch server exposes the following RESTful API endpoints:

### 1. GET `/`
Renders the main web interface.

### 2. GET `/api/movies`
Returns a list of all available movie titles in the dataset.
*   **Response Status**: `200 OK`
*   **Response Body**: Array of strings.

### 3. GET `/api/stats`
Computes and returns metadata stats.
*   **Response Status**: `200 OK`
*   **Response Body**:
    ```json
    {
      "total_movies": 4803,
      "total_genres": 20,
      "top_10_genres": {
        "Drama": 2297,
        "Comedy": 1722,
        ...
      },
      "year_distribution": {
        "1961": 2,
        "1962": 5,
        ...
      }
    }
    ```

### 4. POST `/recommend`
Calculates similarity scores and returns matching movies.
*   **Request Headers**: `Content-Type: application/json`
*   **Request Body**:
    ```json
    {
      "movie": "The Dark Knight",
      "top_n": 5
    }
    ```
*   **Response Status**: `200 OK` (if found), `404 Not Found` (if title is missing), `400 Bad Request` (if request body is invalid).
*   **Example Response Body**:
    ```json
    {
      "movie": "The Dark Knight",
      "selected_movie": {
        "title": "The Dark Knight",
        "genres": ["Drama", "Action", "Crime", "Thriller"],
        "director": "Christopher Nolan",
        "cast": ["Christian Bale", "Heath Ledger", "Aaron Eckhart"],
        "overview": "Batman raises the stakes...",
        "release_year": 2008
      },
      "recommendations": [
        {
          "title": "The Dark Knight Rises",
          "similarity": 0.3802,
          "genres": ["Action", "Crime", "Drama", "Thriller"],
          "director": "Christopher Nolan",
          "cast": ["Christian Bale", "Michael Caine", "Gary Oldman"],
          "overview": "Following the death of...",
          "release_year": 2012
        },
        ...
      ]
    }
    ```

---

## Example Recommendations

If you query the system for **The Dark Knight**, it returns:
1.  **The Dark Knight Rises** (38% Match) - Sharing genres, themes (Batman), cast (Christian Bale, Michael Caine), and director (Christopher Nolan).
2.  **Batman Returns** (31% Match) - Sharing genres (Action, Fantasy), keywords (Gotham, Catwoman, Batman), and character universe.
3.  **Batman Begins** (27% Match) - Sharing prequel attributes, director, cast, and comic-book themes.
4.  **Batman: The Dark Knight Returns, Part 2** (27% Match) - Sharing plot themes, character, and genre categories.
5.  **Batman Forever** (24% Match) - Sharing Batman universe keywords and action-thriller characteristics.

---

## Limitations & Future Improvements

### Current Limitations
1.  **Cold Start for New Movies**: Because the system is content-based, it cannot recommend movies that aren't in the static TMDB dataset unless the training pipeline is rerun with new data.
2.  **Synonym Blindness**: TF-IDF checks exact word tokens. If two movies have similar themes but describe them with completely different vocabulary words (e.g. "extraterrestrial" vs "alien"), TF-IDF might not capture this.
3.  **No User Personalization**: Recommendations are based solely on item properties, ignoring user watch histories or ratings.

### Future Improvements
1.  **Hybrid Recommender**: Incorporate Collaborative Filtering (using movie reviews or user ratings) to factor in human opinions and movie quality.
2.  **Word Embeddings (Word2Vec / BERT)**: Replace TF-IDF with semantic word vector embeddings to capture context and synonyms (e.g. mapping "scary" to "spooky" or "extraterrestrial" to "alien").
3.  **External Poster API**: Integrate the TMDB Poster API to fetch and render movie posters dynamically in the recommendation cards.
