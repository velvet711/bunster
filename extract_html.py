import os
import glob
import re
import shutil
import pickle
import numpy as np
import pandas as pd
from bs4 import BeautifulSoup
from colorthief import ColorThief
from sentence_transformers import SentenceTransformer
import string
from gensim.models import Word2Vec
import nltk
from nltk.corpus import stopwords

# Ensure NLTK data is downloaded
nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)

BASE_DIR = 'missing_html'
COVERS_DIR = 'static/covers'
DATABASE_FILE = 'database.csv'
TOP100_FILE = 'top100.csv'
PKL_FILE = 'data/albums_processed.pkl'
W2V_FILE = 'data/w2v_model.bin'

os.makedirs(COVERS_DIR, exist_ok=True)

html_files = glob.glob(os.path.join(BASE_DIR, '*.html'))
print(f"Found {len(html_files)} HTML files to process.")

def rgb_to_hex(rgb):
    return '#{:02x}{:02x}{:02x}'.format(rgb[0], rgb[1], rgb[2])

def clean_text(text):
    if not text:
        return ''
    return ' '.join(text.replace('\n', ' ').split())

new_rows = []
processed_albums_new = []

for html_file in html_files:
    try:
        print(f"Processing: {os.path.basename(html_file).encode('ascii', 'ignore').decode()}")
    except:
        pass
    with open(html_file, 'r', encoding='utf-8') as f:
        soup = BeautifulSoup(f.read(), 'html.parser')
        
    artist_node = soup.select_one('.album_title > .artist')
    artist_name = artist_node.text.strip() if artist_node else 'Unknown'
    
    album_node = soup.select_one('.album_title')
    release_name = 'Unknown'
    if album_node:
        release_name = album_node.get_text(separator=' ', strip=True).replace(artist_name, '').strip()
    
    info_dict = {}
    for row in soup.select('.album_info tr'):
        th = row.select_one('th')
        td = row.select_one('td')
        if th and td:
            key = th.text.strip()
            # For Genres, we might want to split primary and secondary if they are separated by br or something
            if key == 'Genres':
                # Try to find separated genres
                lines = [t.strip() for t in td.stripped_strings if t.strip()]
                if len(lines) >= 2:
                    info_dict['Primary Genres'] = lines[0]
                    info_dict['Secondary Genres'] = ' '.join(lines[1:])
                elif len(lines) == 1:
                    info_dict['Primary Genres'] = lines[0]
                    info_dict['Secondary Genres'] = ''
            else:
                info_dict[key] = clean_text(td.text)
                
    avg_rating_node = soup.select_one('.avg_rating')
    avg_rating = avg_rating_node.text.strip() if avg_rating_node else '0.0'
    
    rating_count_node = soup.select_one('.num_ratings b')
    rating_count = rating_count_node.text.replace(',', '').strip() if rating_count_node else '0'
    
    review_count_node = soup.select_one('.num_reviews b')
    review_count = review_count_node.text.replace(',', '').strip() if review_count_node else '0'
    
    # Fill defaults
    release_date = info_dict.get('Released', '')
    release_type = info_dict.get('Type', 'Album')
    primary_genres = info_dict.get('Primary Genres', info_dict.get('Genres', ''))
    secondary_genres = info_dict.get('Secondary Genres', '')
    descriptors = info_dict.get('Descriptors', '')
    
    # Create DB row
    db_row = {
        'position': '',
        'release_name': release_name,
        'artist_name': artist_name,
        'release_date': release_date,
        'release_type': release_type,
        'primary_genres': primary_genres,
        'secondary_genres': secondary_genres,
        'descriptors': descriptors,
        'avg_rating': float(avg_rating) if avg_rating.replace('.', '', 1).isdigit() else 0.0,
        'rating_count': int(rating_count) if rating_count.isdigit() else 0,
        'review_count': int(review_count) if review_count.isdigit() else 0
    }
    new_rows.append(db_row)
    
    # Process Cover Art
    files_dir = html_file.replace('.html', '_files')
    img_filename = None
    gradient_colors = ['#CFB4F6', '#CFB4F6']
    
    # Sanitize filename for cover
    raw_filename = f"{artist_name}_{release_name}".replace(' ', '_')
    safe_filename = re.sub(r'[<>:"/\\|?*]', '', raw_filename) + '.jpg'
    dest_path = os.path.join(COVERS_DIR, safe_filename)
    
    if os.path.isdir(files_dir):
        # find cover art jpeg
        jpegs = glob.glob(os.path.join(files_dir, '*.jpg'))
        cover = None
        for j in jpegs:
            if 'cover-art' in j.lower() or 'cover art' in j.lower():
                cover = j
                break
        if not cover and jpegs:
            cover = jpegs[0]
            
        if cover:
            shutil.copy2(cover, dest_path)
            try:
                color_thief = ColorThief(dest_path)
                palette = color_thief.get_palette(color_count=3, quality=10)
                if len(palette) >= 2:
                    gradient_colors = [rgb_to_hex(palette[0]), rgb_to_hex(palette[1])]
            except:
                pass
                
    # Prepare pkl data
    processed_albums_new.append({
        'artist': artist_name,
        'album': release_name,
        'cover_path': f"/static/covers/{safe_filename}" if os.path.exists(dest_path) else None,
        'gradient': gradient_colors,
        'descriptors': descriptors,
        'primary_genres': primary_genres,
        'secondary_genres': secondary_genres,
        'release_date': release_date
    })

print(f"Extracted {len(new_rows)} albums. Updating files...")

# 1. Update database.csv and top100.csv
if new_rows:
    new_df = pd.DataFrame(new_rows)
    
    try:
        db_df = pd.read_csv(DATABASE_FILE)
        # Check if they exist to avoid dupes (basic check)
        existing_keys = set(db_df['artist_name'].astype(str) + "___" + db_df['release_name'].astype(str))
        filtered_new = []
        for r in new_rows:
            key = f"{r['artist_name']}___{r['release_name']}"
            if key not in existing_keys:
                filtered_new.append(r)
        
        if filtered_new:
            pd.concat([db_df, pd.DataFrame(filtered_new)], ignore_index=True).to_csv(DATABASE_FILE, index=False)
            print(f"Appended {len(filtered_new)} unique albums to {DATABASE_FILE}")
    except Exception as e:
        print(f"Error updating {DATABASE_FILE}: {e}")
        
    try:
        t100_df = pd.read_csv(TOP100_FILE)
        pd.concat([t100_df, new_df], ignore_index=True).to_csv(TOP100_FILE, index=False)
        print(f"Appended {len(new_df)} albums to {TOP100_FILE}")
    except Exception as e:
        print(f"Error updating {TOP100_FILE}: {e}")

# 2. Update albums_processed.pkl
print("Loading existing PKL data...")
with open(PKL_FILE, 'rb') as f:
    pkl_data = pickle.load(f)
    existing_albums = pkl_data['albums']
    tfidf_vectorizer = pkl_data['tfidf_vectorizer']

# Prepare NLP features
stop_words = set(stopwords.words('english'))
def preprocess_text(text):
    text = text.lower().translate(str.maketrans('', '', string.punctuation))
    return [w for w in text.split() if w not in stop_words]

try:
    w2v_model = Word2Vec.load(W2V_FILE)
except:
    w2v_model = None

print("Loading BERT model...")
bert_model = SentenceTransformer('all-MiniLM-L6-v2')

for album in processed_albums_new:
    text_data = f"{album['descriptors']} {album['primary_genres']} {album['secondary_genres']}"
    album['text_data'] = text_data
    album['processed_text'] = preprocess_text(text_data)
    album['processed_text_str'] = ' '.join(album['processed_text'])
    album['vector'] = bert_model.encode([text_data])[0]
    
    if w2v_model:
        word_vecs = [w2v_model.wv[word] for word in album['processed_text'] if word in w2v_model.wv]
        if len(word_vecs) > 0:
            album['w2v_vector'] = np.mean(word_vecs, axis=0)
        else:
            album['w2v_vector'] = np.zeros(100)
    else:
        album['w2v_vector'] = np.zeros(100)

existing_albums.extend(processed_albums_new)

# Re-run TF-IDF on all albums (existing + new)
print("Recomputing TF-IDF...")
all_processed_strings = [a['processed_text_str'] for a in existing_albums]
tfidf_matrix = tfidf_vectorizer.fit_transform(all_processed_strings)

with open(PKL_FILE, 'wb') as f:
    pickle.dump({
        'albums': existing_albums,
        'tfidf_vectorizer': tfidf_vectorizer,
        'tfidf_matrix': tfidf_matrix
    }, f)

print(f"Successfully processed and added {len(processed_albums_new)} missing albums to the application data!")
