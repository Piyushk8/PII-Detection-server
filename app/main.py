from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from typing import List, Dict, Tuple, Optional
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import easyocr
import re
import io
import base64
from datetime import datetime
import logging
from app.models import PIIDetectionResponse
from app.MaskingService import PIIMaskingService


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="PII Detection and Masking API",
    description="API for detecting and masking Personally Identifiable Information from images",
    version="1.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
pii_service = PIIMaskingService()


@app.get("/")
async def root():
    return {
        "message": "PII Detection and Masking API",
        "version": "1.0.0",
        "status": "active",
    }


@app.get("/health")
async def health_check():
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}


@app.post("/detect-pii", response_model=PIIDetectionResponse)
async def detect_pii(file: UploadFile = File(...)):
    """Detect PII in uploaded image"""
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    try:
        start_time = datetime.now()

        image_bytes = await file.read()

        detected_pii, _ = pii_service.process_image(image_bytes)

        processing_time = (datetime.now() - start_time).total_seconds()

        return PIIDetectionResponse(
            detected_pii=detected_pii,
            total_elements=len(detected_pii),
            processing_time=processing_time,
        )

    except Exception as e:
        logger.error(f"Error processing image: {e}")
        raise HTTPException(status_code=500, detail=f"Error processing image: {str(e)}")


@app.post("/mask-pii")
async def mask_pii(file: UploadFile = File(...)):
    """Detect and mask PII in uploaded image, return masked image"""
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    try:
        image_bytes = await file.read()

        detected_pii, masked_image = pii_service.process_image(image_bytes)

        _, buffer = cv2.imencode(".png", masked_image)
        image_stream = io.BytesIO(buffer.tobytes())

        return StreamingResponse(
            image_stream,
            media_type="image/png",
            headers={"Content-Disposition": "attachment; filename=masked_image.png"},
        )

    except Exception as e:
        logger.error(f"Error processing image: {e}")
        raise HTTPException(status_code=500, detail=f"Error processing image: {str(e)}")


@app.post("/process-image")
async def process_image_complete(file: UploadFile = File(...)):
    """Complete processing: detect PII and return both detection results and masked image"""
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    try:
        start_time = datetime.now()

        image_bytes = await file.read()

        detected_pii, masked_image = pii_service.process_image(image_bytes)

        # Convert masked image to base64
        _, buffer = cv2.imencode(".png", masked_image)
        masked_image_b64 = base64.b64encode(buffer).decode("utf-8")

        processing_time = (datetime.now() - start_time).total_seconds()

        return {
            "detected_pii": [pii.dict() for pii in detected_pii],
            "total_elements": len(detected_pii),
            "processing_time": processing_time,
            "masked_image": f"data:image/png;base64,{masked_image_b64}",
        }

    except Exception as e:
        logger.error(f"Error processing image: {e}")
        raise HTTPException(status_code=500, detail=f"Error processing image: {str(e)}")

