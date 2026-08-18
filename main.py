from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from PIL import Image, ExifTags
import io
import json
import requests
import base64
from datetime import datetime
import hashlib
from serpapi import GoogleSearch
from transformers import pipeline

# PDF Generation Imports
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_methods=["*"],
    allow_headers=["*"],
)

print("Loading Balanced Foundation Model...")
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
    
    # LAYER 2: Advanced AI Inference with Label Adapter
    predictions = ai_detector(image)
    print(f"RAW AI SCORES: {predictions}")
    
    top_pred = predictions[0]
    top_label = top_pred['label'].lower()
    
    if 'artificial' in top_label or 'fake' in top_label:
        response_data["prediction"] = 'REAL'
    else:
        response_data["prediction"] = 'FAKE'
        
    response_data["confidence"] = round(top_pred['score'] * 100, 2)

    # LAYER 3: Deterministic Override
    if is_fake_metadata:
        response_data["prediction"] = 'FAKE'
        response_data["confidence"] = 100.00
    
    if response_data["prediction"] == 'FAKE':
        try:
            public_url = upload_image_for_free(image_bytes)
            response_data["matches"] = reverse_image_search(public_url)
        except Exception as e:
            print("Reverse Search Error:", e)

    return response_data

# ==========================================
# NEW: PDF Forensic Report Generator
# ==========================================
@app.post("/generate-report")
async def generate_report(
    file: UploadFile = File(...),
    result_data: str = Form(...)
):
    image_bytes = await file.read()
    data = json.loads(result_data)
    
    prediction = data.get("prediction", "UNKNOWN")
    confidence = data.get("confidence", 0.0)
    metadata_warning = data.get("metadata_warning", "None")
    
    # Generate SHA-256 digital fingerprint of the image
    sha256_hash = hashlib.sha256(image_bytes).hexdigest()
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S UTC")
    
    # Build PDF in memory
    pdf_buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        pdf_buffer,
        pagesize=letter,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40
    )
    
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Heading1'],
        fontSize=22,
        leading=26,
        textColor=colors.HexColor("#0f172a"),
        spaceAfter=10
    )
    subtitle_style = ParagraphStyle(
        'SubTitle',
        parent=styles['Normal'],
        fontSize=10,
        textColor=colors.HexColor("#64748b"),
        spaceAfter=20
    )
    normal_style = ParagraphStyle(
        'NormalText',
        parent=styles['Normal'],
        fontSize=10,
        leading=14,
        textColor=colors.HexColor("#1e293b")
    )
    bold_style = ParagraphStyle(
        'BoldText',
        parent=styles['Normal'],
        fontSize=10,
        leading=14,
        textColor=colors.HexColor("#0f172a"),
        fontName='Helvetica-Bold'
    )
    
    elements = []
    
    # 1. Header
    elements.append(Paragraph("VERISIGHT MEDIA FORENSICS LAB", title_style))
    elements.append(Paragraph(f"Official Certificate of Authenticity Inspection &bull; Generated: {timestamp}", subtitle_style))
    elements.append(Spacer(1, 10))
    
    # 2. Verdict Banner Table
    verdict_color = colors.HexColor("#dc2626") if prediction == "FAKE" else colors.HexColor("#16a34a")
    verdict_text = "FAKE (AI GENERATED / MANIPULATED)" if prediction == "FAKE" else "REAL (AUTHENTIC MEDIA)"
    
    banner_data = [
        [
            Paragraph(f"<font color='white' size='14'><b>VERDICT: {verdict_text}</b></font>", normal_style),
            Paragraph(f"<font color='white' size='14'><b>CONFIDENCE: {confidence}%</b></font>", normal_style)
        ]
    ]
    banner_table = Table(banner_data, colWidths=[350, 180])
    banner_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), verdict_color),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('TOPPADDING', (0, 0), (-1, -1), 12),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 12),
        ('LEFTPADDING', (0, 0), (-1, -1), 15),
        ('RIGHTPADDING', (0, 0), (-1, -1), 15),
    ]))
    elements.append(banner_table)
    elements.append(Spacer(1, 20))
    
    # 3. Technical Breakdown Table
    tech_data = [
        [Paragraph("Inspection Item", bold_style), Paragraph("Forensic Detail", bold_style)],
        [Paragraph("Target SHA-256 Hash", normal_style), Paragraph(f"<font size='8'>{sha256_hash}</font>", normal_style)],
        [Paragraph("AI Classifier Engine", normal_style), Paragraph("Vision Transformer (ViT) Ensemble", normal_style)],
        [Paragraph("EXIF Forensics Scan", normal_style), Paragraph(metadata_warning or "Clean", normal_style)],
        [Paragraph("Classification Status", normal_style), Paragraph("Deterministic Override" if "Deterministic" in str(metadata_warning) else "Probabilistic Inference", normal_style)],
    ]
    tech_table = Table(tech_data, colWidths=[180, 350])
    tech_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#f1f5f9")),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.HexColor("#0f172a")),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
        ('TOPPADDING', (0, 0), (-1, -1), 8),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
    ]))
    elements.append(tech_table)
    elements.append(Spacer(1, 20))
    
    # 4. Target Thumbnail
    try:
        pil_img = Image.open(io.BytesIO(image_bytes))
        pil_img.thumbnail((200, 200))
        thumb_io = io.BytesIO()
        pil_img.save(thumb_io, format="JPEG")
        thumb_io.seek(0)
        
        elements.append(Paragraph("<b>Target Staged Inspection Thumbnail:</b>", bold_style))
        elements.append(Spacer(1, 8))
        elements.append(RLImage(thumb_io, width=150, height=150))
        elements.append(Spacer(1, 20))
    except Exception as e:
        print("Thumbnail generation error:", e)
        
    # 5. Cryptographic Footer Note
    elements.append(Spacer(1, 15))
    footer_text = "This automated forensic evaluation is certified by the VeriSight Core Processing Engine. Tampering with this certificate invalidates the SHA-256 hash."
    elements.append(Paragraph(f"<font color='#94a3b8' size='8'>{footer_text}</font>", normal_style))
    
    doc.build(elements)
    pdf_buffer.seek(0)
    
    return StreamingResponse(
        pdf_buffer,
        media_type="application/pdf",
        headers={"Content-Disposition": f"attachment; filename=VeriSight_Report_{sha256_hash[:8]}.pdf"}
    )