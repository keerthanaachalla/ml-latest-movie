import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

# ----------------------------
# 1️⃣ Load datasets
# ----------------------------
movies = pd.read_csv(r"D:\machine_learning_projects\mlnewmovie\ml-latest-small\movies.csv")
ratings = pd.read_csv(r"D:\machine_learning_projects\mlnewmovie\ml-latest-small\ratings.csv")

# ----------------------------
# 2️⃣ Remove unpopular movies
# ----------------------------
# Count number of ratings per movie
movie_rating_count = ratings.groupby('movieId')['rating'].count()

# Keep only movies with >= 10 ratings
popular_movies = movie_rating_count[movie_rating_count >= 10].index
ratings_filtered = ratings[ratings['movieId'].isin(popular_movies)]

print(movies.head())
print(ratings.head())

print(movies.shape)
print(ratings.shape)
# Merge filtered ratings with movies
data = pd.merge(ratings_filtered, movies, on="movieId")
print(data.head())
# ----------------------------
# 3️⃣ Create user-movie matrix
# ----------------------------
movie_matrix = data.pivot_table(index='userId', columns='title', values='rating').fillna(0)
print(movie_matrix.head())
# ----------------------------
# 4️⃣ Compute user similarity
# ----------------------------
similarity = cosine_similarity(movie_matrix)
similarity_df = pd.DataFrame(similarity, index=movie_matrix.index, columns=movie_matrix.index)

# ----------------------------
# 5️⃣ Weighted recommendation function
# ----------------------------
def recommend_movies(user_id, top_n=10, top_sim_users=5):
    # Get similarity scores for the user
    sim_users = similarity_df[user_id].sort_values(ascending=False)[1:top_sim_users+1]
    
    # Get ratings of top similar users
    sim_users_ratings = movie_matrix.loc[sim_users.index]
    
    # Weighted ratings based on similarity
    weighted_ratings = sim_users_ratings.T.dot(sim_users) / sim_users.sum()
    
    # Recommend movies user hasn't rated
    user_rated = movie_matrix.loc[user_id]
    recommendations = weighted_ratings[user_rated == 0]
    
    return recommendations.sort_values(ascending=False).head(top_n)

# ----------------------------
# 6️⃣ Movie search function
# ----------------------------
def search_movie(query):
    """Search movies by title (partial or full match)"""
    return movies[movies['title'].str.contains(query, case=False, regex=False)]

# ----------------------------
# 7️⃣ Test the system
# ----------------------------
print("=== Recommendations for User 1 ===")
print(recommend_movies(1))

print("\n=== Search Results for 'Avengers' ===")
print(search_movie("Avengers"))