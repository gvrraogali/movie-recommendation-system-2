# Import required libraries
import pandas as pd
import streamlit as st
import re
import nltk

from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------------
# Streamlit Title
# -----------------------------
st.title("Movie Recommendation System")

# -----------------------------
# Download Stopwords Safely
# -----------------------------
try:
    stop_words = set(stopwords.words("english"))

except:
    nltk.download("stopwords")
    stop_words = set(stopwords.words("english"))

# -----------------------------
# Load Dataset
# -----------------------------
try:
    # Dataset should be in same folder
    data = pd.read_csv("tmdb_5000_movies.csv")

except FileNotFoundError:
    st.error("Dataset file not found.")
    st.stop()

except Exception as e:
    st.error(f"Error loading dataset: {e}")
    st.stop()

# -----------------------------
# Select Required Columns
# -----------------------------
data = data[["title", "overview"]]

# -----------------------------
# Handle Missing Values
# -----------------------------
data["overview"] = data["overview"].fillna("")

# -----------------------------
# Text Cleaning Function
# -----------------------------
def clean_text(text):

    # Convert to lowercase
    text = text.lower()

    # Remove special characters
    text = re.sub(r"[^a-zA-Z0-9 ]", " ", text)

    # Split into words
    words = text.split()

    # Remove stopwords
    words = [
        word for word in words
        if word not in stop_words
    ]

    # Join words again
    return " ".join(words)

# -----------------------------
# Apply Text Cleaning
# -----------------------------
data["clean_text"] = data["overview"].apply(clean_text)

# -----------------------------
# TF-IDF Vectorization
# -----------------------------
vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2)
)

# Convert text into vectors
tfidf_matrix = vectorizer.fit_transform(
    data["clean_text"]
)

# -----------------------------
# Recommendation Function
# -----------------------------
def recommend(movie_name, top_n=5):

    try:

        # Check movie exists
        if movie_name not in data["title"].values:
            return []

        # Get movie index
        movie_index = data[
            data["title"] == movie_name
        ].index[0]

        # Compute similarity dynamically
        similarity_scores = cosine_similarity(
            tfidf_matrix[movie_index],
            tfidf_matrix
        )

        # Convert to list
        similarity_scores = list(
            enumerate(similarity_scores[0])
        )

        # Sort movies
        similarity_scores = sorted(
            similarity_scores,
            key=lambda x: x[1],
            reverse=True
        )

        # Remove selected movie
        similarity_scores = similarity_scores[
            1:top_n + 1
        ]

        # Store recommendations
        recommended_movies = []

        for movie in similarity_scores:

            index = movie[0]

            recommended_movies.append(
                data.iloc[index]["title"]
            )

        return recommended_movies

    except Exception as e:
        st.error(
            f"Error generating recommendations: {e}"
        )
        return []

# -----------------------------
# Movie Dropdown
# -----------------------------
selected_movie = st.selectbox(
    "Select a Movie",
    sorted(data["title"].values)
)

# -----------------------------
# Recommendation Button
# -----------------------------
if st.button("Recommend"):

    # Get recommendations
    recommendations = recommend(selected_movie)

    # Display results
    if recommendations:

        st.subheader("Recommended Movies")

        for movie in recommendations:
            st.write(movie)

    else:
        st.warning("No recommendations found.")