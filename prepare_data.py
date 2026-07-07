import pandas as pd
import requests
import os
import json
import pickle
import string
import numpy as np
import re
from colorthief import ColorThief
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from gensim.models import Word2Vec
import nltk
from nltk.corpus import stopwords
import time
from io import BytesIO

# Download NLTK data
nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)

# Configuration
TOP100_FILE = 'top100.txt'
DATABASE_FILE = 'database.csv'
COVERS_DIR = 'static/covers'
OUTPUT_FILE = 'data/albums_processed.pkl'

os.makedirs(COVERS_DIR, exist_ok=True)
os.makedirs('data', exist_ok=True)

# Load database
df = pd.read_csv(DATABASE_FILE)

# Parse top100.txt
with open(TOP100_FILE, 'r', encoding='utf-8') as f:
    lines = [line.strip() for line in f if line.strip()]

top100_albums = []
for line in lines:
    if ' - ' in line:
        artist, album = line.split(' - ', 1)
        top100_albums.append({'artist': artist.strip(), 'album': album.strip()})
    else:
        print(f"Skipping malformed line: {line}")

# Match with database
matched_data = []
not_found = []

import re
def clean_title(title):
    t = re.sub(r'\(.*?\)', '', title)
    t = re.sub(r'\[.*?\]', '', t)
    t = re.sub(r'(?i)\s*-\s*reissue.*', '', t)
    t = re.sub(r'(?i)\s*-\s*remaster.*', '', t)
    return t.strip()

for item in top100_albums:
    clean_artist = clean_title(item['artist'])
    clean_album = clean_title(item['album'])
    
    # Case insensitive matching
    match = df[
        (df['artist_name'].str.contains(clean_artist, case=False, na=False, regex=False)) &
        (df['release_name'].str.contains(clean_album, case=False, na=False, regex=False))
    ]
    if not match.empty:
        # Take the first match
        row = match.iloc[0]
        matched_data.append(row)
    else:
        # Try finding by just album name if artist is slightly different
        match_album = df[df['release_name'].str.contains(clean_album, case=False, na=False, regex=False)]
        if not match_album.empty:
             # ONLY accept the album if the artist name has some similarity
             best_match = None
             item_artist_words = set(clean_artist.lower().split())
             for idx, r in match_album.iterrows():
                 db_artist = str(r['artist_name']).lower()
                 if any(len(w) > 3 and w in db_artist for w in item_artist_words) or db_artist in clean_artist.lower() or clean_artist.lower() in db_artist:
                     best_match = r
                     break
             
             if best_match is not None:
                 matched_data.append(best_match)
             else:
                 not_found.append(item)
        else:
             not_found.append(item)

print(f"Found {len(matched_data)} out of {len(top100_albums)} albums in database.")

with open('scratch/missing_albums.txt', 'w', encoding='utf-8') as f:
    for item in not_found:
        f.write(f"{item['artist']} - {item['album']}\n")
print(f"Saved {len(not_found)} missing albums to scratch/missing_albums.txt")

matched_df = pd.DataFrame(matched_data)
matched_df.to_csv('top100.csv', index=False)
print("Saved matched database entries to top100.csv")

# Fetch covers and extract colors
def get_itunes_cover(artist, album):
    url = "https://itunes.apple.com/search"
    params = {
        "term": f"{artist} {album}",
        "media": "music",
        "entity": "album",
        "limit": 1
    }
    try:
        response = requests.get(url, params=params)
        data = response.json()
        if data['resultCount'] > 0:
            img_url = data['results'][0]['artworkUrl100'].replace('100x100bb', '600x600bb')
            return img_url
    except Exception as e:
        print(f"Error fetching cover: {e}")
    return None

def rgb_to_hex(rgb):
    return '#{:02x}{:02x}{:02x}'.format(rgb[0], rgb[1], rgb[2])

processed_albums = []
print("Fetching covers and calculating gradients...")
for idx, row in matched_df.iterrows():
    artist = row['artist_name']
    album = row['release_name']
    
    # Sanitize filename (remove characters invalid on Windows)
    raw_filename = f"{artist}_{album}".replace(' ', '_')
    img_filename = re.sub(r'[<>:"/\\|?*]', '', raw_filename) + '.jpg'
    img_path = os.path.join(COVERS_DIR, img_filename)
    
    gradient_colors = ['#CFB4F6', '#CFB4F6'] # Default
    
    if not os.path.exists(img_path):
        img_url = get_itunes_cover(artist, album)
        if img_url:
            try:
                img_data = requests.get(img_url).content
                with open(img_path, 'wb') as f:
                    f.write(img_data)
            except Exception as e:
                print(f"Error downloading image (ID: {idx}): {e}")
    
    if os.path.exists(img_path):
        try:
            color_thief = ColorThief(img_path)
            palette = color_thief.get_palette(color_count=3, quality=10)
            if len(palette) >= 2:
                gradient_colors = [rgb_to_hex(palette[0]), rgb_to_hex(palette[1])]
        except Exception as e:
            pass

    processed_albums.append({
        'artist': artist,
        'album': album,
        'cover_path': f"/static/covers/{img_filename}" if os.path.exists(img_path) else None,
        'gradient': gradient_colors,
        'descriptors': str(row.get('descriptors', '')),
        'primary_genres': str(row.get('primary_genres', '')),
        'secondary_genres': str(row.get('secondary_genres', '')),
        'release_date': str(row.get('release_date', ''))
    })
    time.sleep(0.5)

# ---------------------------------------------------------
# Create Features exactly as in the notebook + BERT for UX
# ---------------------------------------------------------

# Combine text data for TF-IDF / Word2Vec
for album in processed_albums:
    text_data = f"{album['descriptors']} {album['primary_genres']} {album['secondary_genres']}"
    album['text_data'] = text_data

stop_words = set(stopwords.words('english'))

def preprocess_text(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return words

for album in processed_albums:
    album['processed_text'] = preprocess_text(album['text_data'])
    album['processed_text_str'] = ' '.join(album['processed_text'])

# TF-IDF
tfidf_vectorizer = TfidfVectorizer()
all_processed_strings = [a['processed_text_str'] for a in processed_albums]
tfidf_matrix = tfidf_vectorizer.fit_transform(all_processed_strings)

# Word2Vec
all_processed_words = [a['processed_text'] for a in processed_albums]
w2v_model = Word2Vec(sentences=all_processed_words, vector_size=100, window=5, min_count=1, workers=4)

# We will ALSO use SentenceTransformer for user prompt matching, because user input is a full sentence
# and comparing BERT vectors is the best way to preserve context as requested.
print("Loading NLP model and computing BERT embeddings...")
bert_model = SentenceTransformer('all-MiniLM-L6-v2')
bert_texts = [f"{a['text_data']}" for a in processed_albums]
bert_embeddings = bert_model.encode(bert_texts)

for i, album in enumerate(processed_albums):
    # Store BERT embedding
    album['vector'] = bert_embeddings[i]
    
    # Calculate Word2Vec average vector for this album
    word_vecs = [w2v_model.wv[word] for word in album['processed_text'] if word in w2v_model.wv]
    if len(word_vecs) > 0:
        album['w2v_vector'] = np.mean(word_vecs, axis=0)
    else:
        album['w2v_vector'] = np.zeros(100)

# Save everything to disk
with open(OUTPUT_FILE, 'wb') as f:
    pickle.dump({
        'albums': processed_albums,
        'tfidf_vectorizer': tfidf_vectorizer,
        'tfidf_matrix': tfidf_matrix
    }, f)
# Also save w2v model
w2v_model.save("data/w2v_model.bin")

print(f"Successfully processed {len(processed_albums)} albums and saved.")
