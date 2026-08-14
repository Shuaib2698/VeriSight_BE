from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import torch
from torchvision import models, transforms
from PIL import Image
import io
import json
from serpapi import GoogleSearch

app = FastAPI()

# Allow frontend to communicate with backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # In production, restrict this to your Next.js URL
    allow_methods=["*"],
    allow_headers=["*"],
)

# 1. Load the Model
device = torch.device("cpu")
model = models.efficientnet_b0(pretrained=False)
model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, 2)
model.load_state_dict(torch.load('verisight_model.pth', map_location=device))
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

classes = ['REAL', 'FAKE']

# 2. SerpApi Google Lens Function
def reverse_image_search(image_url: str):
    # Note: SerpApi Lens requires a public URL. In a full production app, 
    # you would temporarily upload the user's file to a cloud bucket (like AWS S3) first.
    params = {
      "api_key": "YOUR_SERPAPI_KEY", # Get this from serpapi.com
      "engine": "google_lens",
      "url": image_url 
    }
    search = GoogleSearch(params)
    results = search.get_dict()
    
    matches = []
    if "visual_matches" in results:
        # Extract the top 3 matches
        for match in results["visual_matches"][:3]:
            matches.append({
                "title": match.get("title"),
                "link": match.get("link"),
                "thumbnail": match.get("thumbnail")
            })
    return matches

# 3. The API Endpoint
@app.post("/analyze-image")
async def analyze_image(file: UploadFile = File(...)):
    # Read the uploaded image
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    
    # Process through the AI model
    input_tensor = transform(image).unsqueeze(0)
    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
        confidence, predicted_idx = torch.max(probabilities, 0)
    
    result = classes[predicted_idx]
    confidence_score = confidence.item() * 100
    
    response_data = {
        "status": "success",
        "prediction": result,
        "confidence": round(confidence_score, 2),
        "matches": []
    }
    
    # If fake, trigger reverse search (using a placeholder URL for local dev)
    if result == 'FAKE':
        # Replace with logic to upload to a bucket and get a public URL
        demo_url = "https://i.imgur.com/HBrB8p0.jpeg" 
        try:
            matches = reverse_image_search(demo_url)
            response_data["matches"] = matches
        except Exception as e:
            print("SerpApi Error:", e)

    return response_data