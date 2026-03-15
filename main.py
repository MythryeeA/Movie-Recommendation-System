import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from bs4 import BeautifulSoup
import pickle
import requests

# ------------------------------
# Load Sentiment Model
# ------------------------------
clf = pickle.load(open('nlp_model.pkl', 'rb'))
vectorizer = pickle.load(open('tranform.pkl', 'rb'))

# ------------------------------
# Create Similarity Matrix
# ------------------------------
def create_similarity():
    data = pd.read_csv('main_data.csv')
    cv = CountVectorizer()
    count_matrix = cv.fit_transform(data['comb'])
    similarity = cosine_similarity(count_matrix)
    return data, similarity

data, similarity = create_similarity()

# ------------------------------
# Recommendation Function
# ------------------------------
def rcmd(movie_name):
    movie_name = movie_name.lower()

    if movie_name not in data['movie_title'].values:
        return "Sorry! The movie you requested is not in our database."

    idx = data[data['movie_title'] == movie_name].index[0]
    scores = list(enumerate(similarity[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)[1:11]

    recommended = [data.iloc[i[0]].movie_title for i in scores]
    return recommended

# ------------------------------
# Convert String List to Python List
# ------------------------------
def convert_to_list(my_list):
    my_list = my_list.split('","')
    my_list[0] = my_list[0].replace('["','')
    my_list[-1] = my_list[-1].replace('"]','')
    return my_list

# ------------------------------
# Auto Suggestions
# ------------------------------
def get_suggestions():
    return list(data['movie_title'].str.capitalize())

# ------------------------------
# Flask App
# ------------------------------
app = Flask(__name__)

@app.route("/")
@app.route("/home")
def home():
    suggestions = get_suggestions()
    return render_template('home.html', suggestions=suggestions)

# ------------------------------
# Similarity Route (AJAX)
# ------------------------------
@app.route("/similarity", methods=["POST"])
def similarity_route():
    movie = request.form.get("name")

    if not movie:
        return "Invalid Request"

    result = rcmd(movie)

    if isinstance(result, str):
        return result
    else:
        return "---".join(result)

# ------------------------------
# Recommend Route
# ------------------------------
@app.route("/recommend", methods=["POST"])
def recommend():

    form = request.form

    if not form:
        return "Invalid Request"

    title = form.get('title')
    cast_ids = form.get('cast_ids')
    cast_names = form.get('cast_names')
    cast_chars = form.get('cast_chars')
    cast_bdays = form.get('cast_bdays')
    cast_bios = form.get('cast_bios')
    cast_places = form.get('cast_places')
    cast_profiles = form.get('cast_profiles')
    imdb_id = form.get('imdb_id')
    poster = form.get('poster')
    genres = form.get('genres')
    overview = form.get('overview')
    vote_average = form.get('rating')
    vote_count = form.get('vote_count')
    release_date = form.get('release_date')
    runtime = form.get('runtime')
    status = form.get('status')
    rec_movies = form.get('rec_movies')
    rec_posters = form.get('rec_posters')

    # Convert string lists
    rec_movies = convert_to_list(rec_movies)
    rec_posters = convert_to_list(rec_posters)
    cast_names = convert_to_list(cast_names)
    cast_chars = convert_to_list(cast_chars)
    cast_profiles = convert_to_list(cast_profiles)
    cast_bdays = convert_to_list(cast_bdays)
    cast_bios = convert_to_list(cast_bios)
    cast_places = convert_to_list(cast_places)

    cast_ids = cast_ids.strip("[]").split(',')

    for i in range(len(cast_bios)):
        cast_bios[i] = cast_bios[i].replace(r'\n', '\n').replace(r'\"','\"')

    movie_cards = {rec_posters[i]: rec_movies[i] for i in range(len(rec_posters))}
    casts = {cast_names[i]: [cast_ids[i], cast_chars[i], cast_profiles[i]] for i in range(len(cast_profiles))}
    cast_details = {cast_names[i]: [cast_ids[i], cast_profiles[i], cast_bdays[i], cast_places[i], cast_bios[i]] for i in range(len(cast_places))}

    # ------------------------------
    # IMDB Reviews Scraping
    # ------------------------------
    url = f'https://www.imdb.com/title/{imdb_id}/reviews/'
    headers = {'User-Agent': 'Mozilla/5.0'}

    response = requests.get(url, headers=headers)

    movie_reviews = {}

    if response.status_code == 200:
        soup = BeautifulSoup(response.content, 'lxml')
        review_divs = soup.find_all("div", {"class": "ipc-html-content-inner-div"})

        for review in review_divs:
            if review.string:
                review_text = review.string
                review_vector = vectorizer.transform([review_text])
                prediction = clf.predict(review_vector)
                sentiment = "Good" if prediction[0] == 1 else "Bad"
                movie_reviews[review_text] = sentiment

    return render_template(
        'recommend.html',
        title=title,
        poster=poster,
        overview=overview,
        vote_average=vote_average,
        vote_count=vote_count,
        release_date=release_date,
        runtime=runtime,
        status=status,
        genres=genres,
        movie_cards=movie_cards,
        reviews=movie_reviews,
        casts=casts,
        cast_details=cast_details
    )

# ------------------------------
# Run App
# ------------------------------
if __name__ == "__main__":
    app.run(debug=True)