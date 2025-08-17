# movie-recommendation-system
Movie Recommendation system for easy and convenient access to movies you like.
# 🎬 Movie Recommendation System (Content-Based)

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# 1. Load dataset
# Make sure movies.csv has at least 2 columns: 'title', 'genres'
movies = pd.read_csv("movies.csv")

# Preview
print("Dataset sample:")
print(movies.head())

# 2. Fill NaN with empty strings
movies["genres"] = movies["genres"].fillna("")

# 3. Convert genres into feature vectors
vectorizer = CountVectorizer(stop_words="english")
genre_matrix = vectorizer.fit_transform(movies["genres"])

# 4. Compute cosine similarity
cosine_sim = cosine_similarity(genre_matrix, genre_matrix)

# 5. Create reverse map (movie title → index)
indices = pd.Series(movies.index, index=movies["title"]).drop_duplicates()

# 6. Recommendation function
def recommend_movies(title, num_recommendations=5):
    if title not in indices:
        return f"Movie '{title}' not found in dataset."
    
    idx = indices[title]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:num_recommendations+1]
    movie_indices = [i[0] for i in sim_scores]
    
    return movies["title"].iloc[movie_indices].tolist()

# Example usage
print("\nRecommendations for 'The Matrix':")
print(recommend_movies("The Matrix", 5))
