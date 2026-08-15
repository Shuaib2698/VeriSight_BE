from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import io
import requests
import base64
from serpapi import GoogleSearch

# NEW: Import Hugging Face Pipeline
from transformers import pipeline

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_methods=["*"],
    allow_headers=["*"],
)

# 1. Load the Enterprise Foundation Model
print("Downloading and loading high-res AI detection model...")
# This will download the model weights (approx 340MB) the very first time you run it
ai_detector = pipeline("image-classification", model="Organika/sdxl-detector")
print("Model loaded successfully!")

# 2. FREE Image Hosting Function (ImgBB)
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

# 3. SerpApi Google Lens Function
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

# 4. The API Endpoint
@app.post("/analyze-image")
async def analyze_image(file: UploadFile = File(...)):
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    
    # Process through the Hugging Face ViT model
    predictions = ai_detector(image)
    
    # The pipeline returns a list sorted by confidence. We grab the top result.
    top_prediction = predictions[0]
    raw_label = top_prediction['label'].lower()
    
    # Translate the model's specific label into our UI's FAKE/REAL standard
    if raw_label in ['artificial', 'fake', 'ai-generated', 'generated']:
        result = 'FAKE'
    else:
        result = 'REAL'
        
    confidence_score = top_prediction['score'] * 100
    
    response_data = {
        "status": "success",
        "prediction": result,
        "confidence": round(confidence_score, 2),
        "matches": []
    }
    
    # Trigger reverse search if FAKE
    if result == 'FAKE':
        try:
            public_url = upload_image_for_free(image_bytes)
            matches = reverse_image_search(public_url)
            response_data["matches"] = matches
        except Exception as e:
            print("Reverse Search Error:", e)

    return response_data