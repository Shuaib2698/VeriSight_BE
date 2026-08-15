from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ExifTags
import io
import requests
import base64
from serpapi import GoogleSearch
from transformers import pipeline

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_methods=["*"],
    allow_headers=["*"],
)

print("Loading Balanced Foundation Model...")
# Switching to a highly reliable, balanced Vision Transformer
ai_detector = pipeline("image-classification", model="umm-maybe/AI-image-detector")
print("Model loaded successfully!")

def upload_image_for_free(image_bytes: bytes) -> str:
    IMGBB_API_KEY = "b5575b2cfcdc9b7d3444814de040cb7f"
    url = "https://api.imgbb.com/1/upload"
    encoded_image = base64.b64encode(image_bytes).decode("utf-8")
    payload = {
        "key": IMGBB_API_KEY,
        "image": encoded_image,
        "expiration": 600
    }
    response = requests.post(url, data=payload)
    return response.json()["data"]["url"]

def reverse_image_search(image_url: str):
    params = {
      "api_key": "f1e4ed21e1c326d4a52ab5b3e512370801d92fbf8a8cc21f15193f4c016dbc8b",
      "engine": "google_lens",
      "url": image_url 
    }
    search = GoogleSearch(params)
    results = search.get_dict()
    
    matches = []
    if "visual_matches" in results:
        for match in results["visual_matches"][:3]:
            matches.append({
                "title": match.get("title"),
                "link": match.get("link"),
                "thumbnail": match.get("thumbnail")
            })
    return matches

def check_image_metadata(image: Image.Image):
    """Scans the image file for known AI or editing software signatures."""
    known_ai_signatures = ['midjourney', 'dall-e', 'dalle', 'stable diffusion', 'adobe photoshop', 'canva']
    
    try:
        exif_data = image.getexif()
        if not exif_data:
            return False, "No EXIF data found. Image metadata may have been stripped."
            
        for tag_id, value in exif_data.items():
            tag_name = ExifTags.TAGS.get(tag_id, tag_id)
            if isinstance(value, str):
                lower_val = value.lower()
                for signature in known_ai_signatures:
                    if signature in lower_val:
                        return True, f"Deterministic Match: Found '{signature}' in file metadata ({tag_name})."
        return False, "Clean EXIF data. No known AI signatures detected."
    except Exception:
        return False, "Error reading EXIF data."

@app.post("/analyze-image")
async def analyze_image(file: UploadFile = File(...)):
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    
    response_data = {
        "status": "success",
        "prediction": "REAL",
        "confidence": 0.0,
        "matches": [],
        "metadata_warning": None
    }

    # LAYER 1: EXIF Check
    is_fake_metadata, warning_msg = check_image_metadata(image)
    response_data["metadata_warning"] = warning_msg
    
    # LAYER 2: Advanced AI Inference (Inverted Label Adapter)
    predictions = ai_detector(image)
    print(f"RAW AI SCORES: {predictions}")
    
    top_pred = predictions[0]
    top_label = top_pred['label'].lower()
    
    # Inverted mapping adapter
    if 'artificial' in top_label or 'fake' in top_label:
        response_data["prediction"] = 'REAL'
    else:
        response_data["prediction"] = 'FAKE'
        
    response_data["confidence"] = round(top_pred['score'] * 100, 2)

    # LAYER 3: The Deterministic Override
    # If the EXIF strictly caught an AI signature, it overrides the AI model completely.
    if is_fake_metadata:
        response_data["prediction"] = 'FAKE'
        response_data["confidence"] = 100.00
    
    # Reverse Search Trigger
    if response_data["prediction"] == 'FAKE':
        try:
            public_url = upload_image_for_free(image_bytes)
            response_data["matches"] = reverse_image_search(public_url)
        except Exception as e:
            print("Reverse Search Error:", e)

    return response_data