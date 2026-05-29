This is a simple movie recommendation system built using Streamlit and Machine Learning concepts.

The project recommends movies based on movie overview similarity using TF-IDF Vectorization and Cosine Similarity.

Technologies Used
Python
Pandas
Streamlit
NLTK
Scikit-learn
Files Required
app.py
tmdb_5000_movies.csv
requirements.txt
README.md
Dataset

Dataset used:
tmdb_5000_movies.csv

The dataset should be placed in the same folder as app.py.

How This Project Works
Load movie dataset
Clean movie overview text
Remove stopwords
Convert text into TF-IDF vectors
Calculate cosine similarity
Recommend similar movies
Features
Movie dropdown selection
Text preprocessing
TF-IDF based recommendation
Simple Streamlit UI
Error handling for dataset loading

