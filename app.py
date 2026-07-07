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
from fastembed import TextEmbedding

app = FastAPI()

# Mount static folder
os.makedirs("static", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

# Load model and data
OUTPUT_FILE = 'data/albums_processed.pkl'
albums_data = []
model = None

@app.on_event("startup")
async def startup_event():
    global albums_data, model
    if os.path.exists(OUTPUT_FILE):
        with open(OUTPUT_FILE, 'rb') as f:
            data = pickle.load(f)
            albums_data = data['albums']
        print(f"Loaded {len(albums_data)} albums.")
    else:
        print("Warning: albums_processed.pkl not found. Please run prepare_data.py first.")
        
    print("Loading fastembed ONNX model...")
    model = TextEmbedding("sentence-transformers/all-MiniLM-L6-v2", cache_dir="data/fastembed_cache")
    print("Model loaded.")

class RecommendationRequest(BaseModel):
    prompt: str

@app.get("/", response_class=HTMLResponse)
async def read_index():
    with open("static/index.html", "r", encoding="utf-8") as f:
        return f.read()

@app.post("/recommend")
async def recommend(req: RecommendationRequest):
    if not albums_data or model is None:
        return {"error": "Album data not loaded."}
    
    # Calculate similarities using fastembed BERT ONNX
    prompt_vector = list(model.embed([req.prompt]))[0]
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
