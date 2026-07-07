from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import pickle
import random
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import string
import os

app = FastAPI()

# Mount static folder
os.makedirs("static", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

# Load model and data
OUTPUT_FILE = 'data/albums_processed.pkl'
albums_data = []
tfidf_vectorizer = None
tfidf_matrix = None

@app.on_event("startup")
async def startup_event():
    global albums_data, tfidf_vectorizer, tfidf_matrix
    if os.path.exists(OUTPUT_FILE):
        with open(OUTPUT_FILE, 'rb') as f:
            data = pickle.load(f)
            albums_data = data['albums']
            tfidf_vectorizer = data['tfidf_vectorizer']
            tfidf_matrix = data['tfidf_matrix']
        print(f"Loaded {len(albums_data)} albums and TF-IDF matrix.")
    else:
        print("Warning: albums_processed.pkl not found. Please run prepare_data.py first.")

class RecommendationRequest(BaseModel):
    prompt: str

@app.get("/", response_class=HTMLResponse)
async def read_index():
    with open("static/index.html", "r", encoding="utf-8") as f:
        return f.read()

@app.post("/recommend")
async def recommend(req: RecommendationRequest):
    if not albums_data or tfidf_vectorizer is None or tfidf_matrix is None:
        return {"error": "Album data not loaded."}
    
    # Preprocess prompt
    cleaned_prompt = req.prompt.lower().translate(str.maketrans('', '', string.punctuation))
    
    # Calculate similarities using TF-IDF
    prompt_vector = tfidf_vectorizer.transform([cleaned_prompt])
    similarities = cosine_similarity(prompt_vector, tfidf_matrix)[0]
    
    # Get top 10 matches
    top_indices = np.argsort(similarities)[::-1][:10]
    
    results = []
    for idx in top_indices:
        album = albums_data[idx]
        results.append({
            "artist": album['artist'],
            "album": album['album'],
            "cover_path": album['cover_path'],
            "gradient": album['gradient'],
            "similarity": float(similarities[idx])
        })
        
    return {"recommendations": results}

@app.get("/lucky")
async def lucky():
    if not albums_data:
         return {"error": "Album data not loaded."}
    album = random.choice(albums_data)
    return {
        "artist": album['artist'],
        "album": album['album'],
        "cover_path": album['cover_path'],
        "gradient": album['gradient']
    }
