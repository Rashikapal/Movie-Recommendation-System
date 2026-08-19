import os
import pickle
import pandas as pd
import numpy as np
from flask import Flask, request, jsonify, render_template

app = Flask(__name__)

# Paths to pre-trained model picklings
MODEL_DIR = os.path.join(os.path.dirname(__file__), "model")
MOVIE_DATA_PATH = os.path.join(MODEL_DIR, "movie_data.pkl")
SIMILARITY_MATRIX_PATH = os.path.join(MODEL_DIR, "similarity_matrix.pkl")

# Global pointers to hold dataset & similarity matrices in memory
movies_df = None
similarity_matrix = None
movie_indices = None
models_loaded = False

def load_models():
    """
    Attempts to deserialize pickle files containing the pre-processed
    movie dataframe, cosine similarity matrix, and tfidf vectorizer.
    """
    global movies_df, similarity_matrix, movie_indices, models_loaded
    if os.path.exists(MOVIE_DATA_PATH) and os.path.exists(SIMILARITY_MATRIX_PATH):
        try:
            with open(MOVIE_DATA_PATH, 'rb') as f:
                movies_df = pickle.load(f)
            with open(SIMILARITY_MATRIX_PATH, 'rb') as f:
                similarity_matrix = pickle.load(f)
            
            # Map movie titles (lowercase & stripped) to index indices for rapid lookup
            movie_indices = pd.Series(
                movies_df.index, 
                index=movies_df['title'].str.lower().str.strip()
            ).to_dict()
            models_loaded = True
            print("Successfully loaded recommendation models from disk.")
            return True
        except Exception as e:
            print(f"Error while loading pickle files: {e}")
            models_loaded = False
            return False
    else:
        print("Pickle files do not exist. Please run training/train_recommender.py first.")
        models_loaded = False
        return False

# Load models on server startup
load_models()

@app.route('/')
def home():
    """
    Home page route. If the system is not yet trained, the frontend UI 
    will show instructions/alerts on how to run training.
    """
    global models_loaded
    if not models_loaded:
        # Retry loading if the user has trained models in the background
        load_models()
    return render_template('index.html', models_loaded=models_loaded)

@app.route('/api/movies', methods=['GET'])
def get_movies():
    """
    Returns a JSON list of all movie titles for frontend search autocomplete.
    """
    global models_loaded, movies_df
    if not models_loaded:
        load_models()
        
    if not models_loaded or movies_df is None:
        return jsonify({"error": "Recommendation model files are missing. Please run training/train_recommender.py"}), 503
        
    titles = movies_df['title'].tolist()
    return jsonify(titles)

@app.route('/recommend', methods=['POST'])
def recommend():
    """
    Accepts a POST request with JSON body:
    {
       "movie": "The Dark Knight",
       "top_n": 5
    }
    
    Returns a list of top N movies sorted by cosine similarity score.
    """
    global models_loaded, movies_df, similarity_matrix, movie_indices
    if not models_loaded:
        load_models()
        
    if not models_loaded or movies_df is None or similarity_matrix is None:
        return jsonify({"error": "Model files are missing on server. Recommendation failed."}), 503

    # Safely parse JSON request body
    data = request.get_json(silent=True)
    if not data:
        return jsonify({"error": "Invalid API request. JSON body is required."}), 400
        
    movie_query = data.get('movie')
    if not movie_query or not str(movie_query).strip():
        return jsonify({"error": "Please enter a valid movie title."}), 400

    # Read amount of recommendations desired (default to 5, clamp to positive integers)
    top_n = data.get('top_n', 5)
    try:
        top_n = int(top_n)
        if top_n not in [5, 10]:
            top_n = 5
    except ValueError:
        top_n = 5

    # Normalize lookup query
    normalized_query = str(movie_query).lower().strip()
    
    if normalized_query not in movie_indices:
        return jsonify({"error": "Movie not found. Please select a movie from the available dataset."}), 404

    # Extract database row index
    idx = movie_indices[normalized_query]
    
    # Fetch similarity scores for the chosen movie
    sim_scores = list(enumerate(similarity_matrix[idx]))
    
    # Sort recommendations by cosine similarity score in descending order
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    
    recommendations = []
    for i, score in sim_scores:
        # Skip recommending the exact same movie selected
        if i == idx:
            continue
            
        row = movies_df.iloc[i]
        recommendations.append({
            "title": row['title'],
            "similarity": round(float(score), 4), # Cosine similarity score [0-1]
            "genres": row['display_genres'],
            "cast": row['display_cast'],
            "director": row['display_director'],
            "overview": row['overview'],
            "release_year": int(row['release_year']) if row['release_year'] > 0 else "N/A"
        })
        
        # Stop once we satisfy the requested size (5 or 10)
        if len(recommendations) == top_n:
            break
            
    # Selected movie info to showcase in UI
    selected_row = movies_df.iloc[idx]
    selected_movie_info = {
        "title": selected_row['title'],
        "genres": selected_row['display_genres'],
        "cast": selected_row['display_cast'],
        "director": selected_row['display_director'],
        "overview": selected_row['overview'],
        "release_year": int(selected_row['release_year']) if selected_row['release_year'] > 0 else "N/A"
    }
            
    return jsonify({
        "movie": selected_movie_info['title'],
        "selected_movie": selected_movie_info,
        "recommendations": recommendations
    })

@app.route('/api/stats', methods=['GET'])
def get_stats():
    """
    Computes dataset-level statistics to populate the frontend dashboard cards and charts.
    """
    global models_loaded, movies_df
    if not models_loaded:
        load_models()
        
    if not models_loaded or movies_df is None:
        return jsonify({"error": "Model files are not loaded."}), 503
        
    # Total movies
    total_movies = len(movies_df)
    
    # Extract unique genres and frequency counts
    all_genres = [genre for sublist in movies_df['display_genres'] for genre in sublist]
    unique_genres = list(set(all_genres))
    num_genres = len(unique_genres)
    
    # Calculate genre distributions (top 10)
    genre_counts = pd.Series(all_genres).value_counts().head(10).to_dict()
    
    # Calculate release year distributions (years after 1960)
    year_series = movies_df[movies_df['release_year'] > 1960]['release_year']
    year_distribution = year_series.value_counts().sort_index().to_dict()
    
    return jsonify({
        "total_movies": total_movies,
        "total_genres": num_genres,
        "top_10_genres": genre_counts,
        "year_distribution": year_distribution
    })

if __name__ == "__main__":
    app.run(debug=True, port=5000)
