from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import pickle
import random
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import os
os.environ['TRANSFORMERS_CACHE'] = '/tmp'
os.environ['HF_HOME'] = '/tmp'

app = FastAPI()

# Mount static folder
os.makedirs("static", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

# Load model and data
OUTPUT_FILE = 'data/albums_processed.pkl'
model = None
albums_data = []

@app.on_event("startup")
async def startup_event():
    global model, albums_data
    if os.path.exists(OUTPUT_FILE):
        with open(OUTPUT_FILE, 'rb') as f:
            data = pickle.load(f)
            albums_data = data['albums']
        print(f"Loaded {len(albums_data)} albums.")
    else:
        print("Warning: albums_processed.pkl not found. Please run prepare_data.py first.")
    
    print("Loading SentenceTransformer model...")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    print("Model loaded.")

class RecommendationRequest(BaseModel):
    prompt: str

@app.get("/", response_class=HTMLResponse)
async def read_index():
    with open("static/index.html", "r", encoding="utf-8") as f:
        return f.read()

@app.post("/recommend")
async def recommend(req: RecommendationRequest):
    if not albums_data:
        return {"error": "Album data not loaded."}
    
    prompt_vector = model.encode([req.prompt])[0]
    
    # Calculate similarities using BERT (since prompt is a sentence)
    album_vectors = [a['vector'] for a in albums_data]
    similarities = cosine_similarity([prompt_vector], album_vectors)[0]
    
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
