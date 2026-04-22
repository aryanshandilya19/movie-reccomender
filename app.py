import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Dataset
data = {
    "title": ["Inception", "Interstellar", "The Dark Knight", "Avengers", "Titanic"],
    "genre": ["sci-fi thriller", "sci-fi space", "action crime", "action superhero", "romance drama"]
}

df = pd.DataFrame(data)

# Convert text into vectors
cv = CountVectorizer()
matrix = cv.fit_transform(df["genre"])

# Similarity calculation
similarity = cosine_similarity(matrix)

# Recommendation function
def recommend(movie):
    index = df[df["title"] == movie].index[0]
    distances = list(enumerate(similarity[index]))
    movies = sorted(distances, key=lambda x: x[1], reverse=True)[1:3]
    
    print(f"\nRecommendations for {movie}:")
    for i in movies:
        print(df.iloc[i[0]].title)

# Run
movie_name = input("Enter movie name: ")
recommend(movie_name)