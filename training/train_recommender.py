import os
import json
import pickle
import requests
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Define file paths for TMDB dataset
MOVIES_URL = "https://raw.githubusercontent.com/MarioJayakumar/DataScienceFinalProject/master/tmdb_5000_movies.csv"
CREDITS_URL = "https://raw.githubusercontent.com/MarioJayakumar/DataScienceFinalProject/master/tmdb_5000_credits.csv"

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "dataset")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "model")
VIS_DIR = os.path.join(os.path.dirname(__file__), "..", "visualizations")

MOVIES_PATH = os.path.join(DATA_DIR, "tmdb_5000_movies.csv")
CREDITS_PATH = os.path.join(DATA_DIR, "tmdb_5000_credits.csv")

def download_file(url, dest):
    """
    Downloads a file programmatically from a URL.
    This makes setting up the project seamless without manual download requirements.
    """
    print(f"Downloading {url} to {dest}...")
    response = requests.get(url, stream=True)
    response.raise_for_status()
    with open(dest, 'wb') as f:
        for chunk in response.iter_content(chunk_size=8192):
            if chunk:
                f.write(chunk)
    print("Download complete.")

def main():
    # 1. Ensure target directories exist
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(VIS_DIR, exist_ok=True)

    # 2. Fetch dataset files dynamically
    if not os.path.exists(MOVIES_PATH):
        download_file(MOVIES_URL, MOVIES_PATH)
    else:
        print("Movies dataset already exists.")

    if not os.path.exists(CREDITS_PATH):
        download_file(CREDITS_URL, CREDITS_PATH)
    else:
        print("Credits dataset already exists.")

    # 3. Load data
    print("Loading datasets into Pandas DataFrames...")
    movies = pd.read_csv(MOVIES_PATH)
    credits = pd.read_csv(CREDITS_PATH)

    print(f"Loaded movies shape: {movies.shape}")
    print(f"Loaded credits shape: {credits.shape}")

    # 4. Merge movies and credits
    # The movies dataset has a unique ID column called 'id'
    # The credits dataset has a corresponding column called 'movie_id'
    # We rename 'movie_id' in credits to 'id' and drop 'title' in credits to prevent duplicate title columns.
    credits.rename(columns={'movie_id': 'id'}, inplace=True)
    credits_merged = credits.drop(columns=['title'], errors='ignore')
    
    print("Merging movies and credits datasets...")
    df = pd.merge(movies, credits_merged, on='id')
    print(f"Merged dataset shape: {df.shape}")

    # 5. Data Cleaning and JSON Parsing
    # The columns: genres, keywords, cast, and crew contain stringified JSON lists.
    # We need to convert them into usable Python lists/strings.
    df['overview'] = df['overview'].fillna('')
    df['release_date'] = df['release_date'].fillna('')
    
    def safe_parse_json(val):
        try:
            return json.loads(val)
        except Exception:
            return []

    print("Parsing JSON columns (genres, keywords, cast, crew)...")
    df['genres_parsed'] = df['genres'].apply(safe_parse_json)
    df['keywords_parsed'] = df['keywords'].apply(safe_parse_json)
    df['cast_parsed'] = df['cast'].apply(safe_parse_json)
    df['crew_parsed'] = df['crew'].apply(safe_parse_json)

    # Extract human-readable metadata for display in the web interface
    df['display_genres'] = df['genres_parsed'].apply(lambda x: [i['name'] for i in x])
    df['display_cast'] = df['cast_parsed'].apply(lambda x: [i['name'] for i in x[:5]]) # Keep top 5 for UI display
    
    def get_director(crew_list):
        for crew in crew_list:
            if crew.get('job') == 'Director':
                return crew.get('name', '')
        return ''
    
    df['display_director'] = df['crew_parsed'].apply(get_director)

    # Clean text features for the recommendation algorithm:
    # 1. Convert to lowercase
    # 2. Remove all spaces so terms like "Johnny Depp" become "johnnydepp"
    # This prevents the recommender from matching "Johnny" from "Johnny Depp" with "Johnny" from "Johnny Knoxville".
    def clean_elements(elements):
        return [str.lower(e.replace(" ", "")) for e in elements]

    df['clean_genres'] = df['display_genres'].apply(clean_elements)
    # We restrict to top 3 cast members for similarity to keep it focused on main actors
    df['clean_cast'] = df['cast_parsed'].apply(lambda x: [str.lower(i['name'].replace(" ", "")) for i in x[:3]])
    df['clean_keywords'] = df['keywords_parsed'].apply(lambda x: [str.lower(i['name'].replace(" ", "")) for i in x])
    df['clean_director'] = df['display_director'].apply(lambda x: str.lower(x.replace(" ", "")) if x else '')

    # Extract release year
    df['release_year'] = pd.to_datetime(df['release_date'], errors='coerce').dt.year.fillna(0).astype(int)

    # 6. Combine features into a single text "soup"
    # TF-IDF converts text documents into numbers. By combining these metadata text elements,
    # we represent each movie as a single rich text document describing its context.
    def create_soup(row):
        genres_part = " ".join(row['clean_genres'])
        keywords_part = " ".join(row['clean_keywords'])
        cast_part = " ".join(row['clean_cast'])
        director_part = row['clean_director']
        overview_part = row['overview']
        return f"{overview_part} {genres_part} {keywords_part} {cast_part} {director_part}"

    print("Creating combined feature 'soup' for vectorization...")
    df['soup'] = df.apply(create_soup, axis=1)

    # 7. Convert combined text to vectors using TF-IDF (Term Frequency-Inverse Document Frequency)
    # What TF-IDF does:
    # - Term Frequency: Counts how often a term appears in a movie's soup.
    # - Inverse Document Frequency: Penalizes words that appear very frequently across all movies (like "the", "a", "movie"),
    #   giving higher weight to unique words that specify genre or themes (like "superhero", "dinosaur", "spacetime").
    print("Vectorizing combined text features using TF-IDF...")
    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(df['soup'])
    print(f"TF-IDF matrix shape: {tfidf_matrix.shape} (Movies x Vocabulary Size)")

    # 8. Compute Cosine Similarity
    # What Cosine Similarity measures:
    # - Measures the cosine of the angle between two multi-dimensional vectors in a vector space.
    # - Since values are normalized, the score ranges from 0 to 1 (0 = completely different, 1 = identical).
    # - It checks the direction of the vectors, meaning it is independent of document length.
    print("Computing Cosine Similarity matrix...")
    similarity_matrix = cosine_similarity(tfidf_matrix, tfidf_matrix)
    print(f"Similarity matrix shape: {similarity_matrix.shape} (Movies x Movies)")

    # 9. Create a clean movie dataframe for saving
    # This dataframe contains metadata necessary for rendering recommendations in the UI.
    # We keep: id, title, display_genres, display_cast, display_director, overview, release_year, popularity, vote_average
    movies_export = df[[
        'id', 'title', 'display_genres', 'display_cast', 'display_director', 
        'overview', 'release_year', 'popularity', 'vote_average'
    ]].copy()

    # Save to pickles
    print("Saving models as serialized pickle files...")
    # Save the dataframe
    with open(os.path.join(MODEL_DIR, "movie_data.pkl"), 'wb') as f:
        pickle.dump(movies_export, f)

    # Save similarity matrix
    with open(os.path.join(MODEL_DIR, "similarity_matrix.pkl"), 'wb') as f:
        pickle.dump(similarity_matrix, f)

    # Save vectorizer (optional, useful for folding in new movies in the future)
    with open(os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl"), 'wb') as f:
        pickle.dump(tfidf, f)

    print("Pickle files successfully saved in the 'model/' directory.")

    # 10. Generate visualization files for the dashboard
    print("Generating visualizations for dashboard statistics...")
    generate_visualizations(df)
    print("All tasks completed successfully!")

def generate_visualizations(df):
    # Set standard aesthetics
    sns.set_theme(style="darkgrid")
    
    # 1. Top 10 Genres
    plt.figure(figsize=(10, 6))
    all_genres = [genre for sublist in df['display_genres'] for genre in sublist]
    genres_counts = pd.Series(all_genres).value_counts().head(10)
    
    # Custom vibrant color palette
    colors = sns.color_palette("viridis", len(genres_counts))
    sns.barplot(x=genres_counts.values, y=genres_counts.index, palette=colors)
    plt.title("Top 10 Movie Genres in Dataset", fontsize=14, fontweight='bold', pad=15)
    plt.xlabel("Number of Movies", fontsize=12)
    plt.ylabel("Genre", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(VIS_DIR, "top_genres.png"), dpi=150)
    plt.close()
    
    # 2. Movies by Release Year
    plt.figure(figsize=(10, 6))
    # Filter years (exclude 0 and limit to years after 1960 for cleaner look)
    year_df = df[df['release_year'] > 1960]
    sns.histplot(data=year_df, x='release_year', bins=30, color='#6200ea', kde=True)
    plt.title("Distribution of Movies by Release Year (Post-1960)", fontsize=14, fontweight='bold', pad=15)
    plt.xlabel("Release Year", fontsize=12)
    plt.ylabel("Number of Movies", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(VIS_DIR, "movies_by_year.png"), dpi=150)
    plt.close()
    
    print("Visualizations successfully saved in the 'visualizations/' directory.")

if __name__ == "__main__":
    main()
