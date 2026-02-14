# Movie Recommendation System Project
# Python + Machine Learning (Collaborative Filtering)

# 1️⃣ Import Libraries
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler

# 2️⃣ Load sample dataset
# Use MovieLens 100k dataset or a small CSV
# Make sure 'movies.csv' and 'ratings.csv' are in the same folder
try:
    movies = pd.read_csv("movies.csv")       # movieId, title, genres
    ratings = pd.read_csv("ratings.csv")     # userId, movieId, rating, timestamp
except FileNotFoundError:
    print("Please make sure 'movies.csv' and 'ratings.csv' exist in the folder!")

# Preview data
print("Movies shape:", movies.shape)
print("Ratings shape:", ratings.shape)
print(movies.head())
print(ratings.head())

# 3️⃣ Create User-Item Matrix
user_movie_matrix = ratings.pivot_table(index='userId', columns='movieId', values='rating').fillna(0)

# 4️⃣ Compute Cosine Similarity between movies
movie_similarity = cosine_similarity(user_movie_matrix.T)
movie_similarity_df = pd.DataFrame(movie_similarity, index=user_movie_matrix.columns, columns=user_movie_matrix.columns)

# 5️⃣ Recommendation Function
def recommend_movies(movie_title, movies_df, similarity_df, top_n=5):
    # Find movieId
    try:
        movie_id = movies_df[movies_df['title'] == movie_title]['movieId'].values[0]
    except IndexError:
        print("Movie not found in database.")
        return []

    # Get similarity scores
    sim_scores = similarity_df[movie_id].sort_values(ascending=False)

    # Get top_n similar movies excluding the same movie
    top_movie_ids = sim_scores.index[1:top_n+1]

    recommended_movies = movies_df[movies_df['movieId'].isin(top_movie_ids)]['title'].values
    return recommended_movies

# 6️⃣ Test the Recommendation System
movie_name = "Toy Story (1995)"
recommendations = recommend_movies(movie_name, movies, movie_similarity_df, top_n=5)
print(f"\nTop 5 recommendations for '{movie_name}':")
for i, rec in enumerate(recommendations, 1):
    print(f"{i}. {rec}")

# 7️⃣ Optional: Rating-based user recommendation
def recommend_for_user(user_id, user_movie_matrix, movie_similarity_df, movies_df, top_n=5):
    # Get user's rated movies
    user_ratings = user_movie_matrix.loc[user_id]
    watched_movies = user_ratings[user_ratings > 0].index.tolist()

    # Compute weighted score for all movies
    score_series = pd.Series(dtype=float)
    for movie in watched_movies:
        score_series = score_series.add(movie_similarity_df[movie], fill_value=0)

    # Remove already watched movies
    for movie in watched_movies:
        score_series.drop(movie, inplace=True)

    top_movie_ids = score_series.sort_values(ascending=False).head(top_n).index
    recommended_movies = movies_df[movies_df['movieId'].isin(top_movie_ids)]['title'].values
    return recommended_movies

user_id = 1
user_recommendations = recommend_for_user(user_id, user_movie_matrix, movie_similarity_df, movies, top_n=5)
print(f"\nTop 5 recommendations for User {user_id}:")
for i, rec in enumerate(user_recommendations, 1):
    print(f"{i}. {rec}")
