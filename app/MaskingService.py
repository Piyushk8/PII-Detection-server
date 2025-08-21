from typing import List, Dict, Tuple, Optional
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import easyocr
import re
import logging
from app.models import PIIDetectionResponse, PIIElement

from datetime import datetime



logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Initialize EasyOCR reader
reader = easyocr.Reader(['en'])


class PIIMaskingService:
    def __init__(self):
        # Enhanced PII patterns with better DOB detection
        self.pii_patterns = {
            'aadhaar_number': [
                r'\b\d{4}[\s\-]?\d{4}[\s\-]?\d{4}\b',  # Aadhaar format with optional separators
                r'\b\d{12}\b'  # 12-digit number
            ],
            'phone_number': [
                r'\b(?:\+91[\s\-]?)?[6-9]\d{9}\b',  # Indian phone numbers with country code
                r'\b91[\s\-]?[6-9]\d{9}\b',  # With 91 prefix
                r'\b[6-9]\d{9}\b'  # 10-digit numbers starting with 6-9
            ],
            'email': [
                r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
            ],
            'date_of_birth': [
                # DD/MM/YYYY formats
                r'\b(?:0[1-9]|[12]\d|3[01])[\s\-/\.](0[1-9]|1[0-2])[\s\-/\.](?:19|20)\d{2}\b',
                # DD-MM-YYYY formats  
                r'\b(?:0[1-9]|[12]\d|3[01])[\s\-/\.](0[1-9]|1[0-2])[\s\-/\.]\d{4}\b',
                # YYYY/MM/DD formats
                r'\b(?:19|20)\d{2}[\s\-/\.](0[1-9]|1[0-2])[\s\-/\.](?:0[1-9]|[12]\d|3[01])\b',
                # Flexible date formats with various separators
                r'\b\d{1,2}[\s\-/\.]\d{1,2}[\s\-/\.]\d{4}\b',
                # Month name formats
                r'\b\d{1,2}[\s\-]?(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[\s\-]?\d{4}\b',
                r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[\s\-]?\d{1,2}[\s\-,]?\d{4}\b',
                # Date without separators (DDMMYYYY)
                r'\b(?:0[1-9]|[12]\d|3[01])(?:0[1-9]|1[0-2])(?:19|20)\d{2}\b'
            ],
            'pan_number': [
                r'\b[A-Z]{5}\d{4}[A-Z]{1}\b'  # PAN card format
            ],
            'driving_license': [
                r'\b[A-Z]{2}[\s\-]?\d{13}\b',  # Indian DL format
                r'\b[A-Z]{2}\d{13}\b'
            ],
            'passport_number': [
                r'\b[A-Z]\d{7}\b',  # Indian passport format
                r'\b[A-Z]{2}\d{6}\b'
            ]
        }
        
        # Enhanced keywords that might indicate PII fields
        self.pii_keywords = {
            'name': ['name', 'नाम', 'naam', 'full name', 'candidate name', 'holder name'],
            'father_name': ['father', 'पिता', 'पति', 'husband', "father's name", 'guardian'],
            'address': ['address', 'पता', 'पूरा पता', 'स्थायी पता', 'permanent address', 'correspondence'],
            'dob': ['birth', 'जन्म', 'dob', 'd.o.b', 'date of birth', 'born', 'birth date'],
            'gender': ['gender', 'लिंग', 'sex', 'male', 'female'],
            'mobile': ['mobile', 'phone', 'contact', 'tel', 'cell']
        }

        # Common non-PII words to filter out
        self.non_pii_words = {
            'government', 'india', 'card', 'identity', 'republic', 'of', 'enrollment',
            'unique', 'authority', 'issuing', 'issued', 'valid', 'till', 'signature',
            'photograph', 'address', 'name', 'number', 'date', 'birth', 'gender'
        }

    def extract_text_with_positions(self, image: np.ndarray) -> List[Tuple]:
        """Extract text from image with bounding box coordinates"""
        try:
            results = reader.readtext(image)
            logger.info(f"OCR extracted {len(results)} text regions")
            return results
        except Exception as e:
            logger.error(f"Error in OCR extraction: {e}")
            return []

    def is_valid_date(self, date_str: str) -> bool:
        """Validate if a string represents a valid date"""
        # Remove extra spaces and normalize separators
        normalized = re.sub(r'[\s\-/\.]+', '/', date_str.strip())
        
        date_formats = [
            '%d/%m/%Y', '%m/%d/%Y', '%Y/%m/%d',
            '%d/%m/%y', '%m/%d/%y', '%y/%m/%d'
        ]
        
        for fmt in date_formats:
            try:
                parsed_date = datetime.strptime(normalized, fmt)
                # Check if date is reasonable (between 1900 and current year + 10)
                current_year = datetime.now().year
                if 1900 <= parsed_date.year <= current_year + 10:
                    return True
            except ValueError:
                continue
        return False

    def detect_pii_in_text(self, text: str, bbox: Tuple) -> List[Dict]:
        """Detect PII patterns in extracted text with improved logic"""
        detected_pii = []
        text_clean = text.strip()
        text_lower = text_clean.lower()
        
        # Skip very short or common words
        if len(text_clean) < 3 or text_lower in self.non_pii_words:
            return detected_pii
        
        # Pattern-based detection with validation
        for pii_type, patterns in self.pii_patterns.items():
            for pattern in patterns:
                matches = re.finditer(pattern, text_clean, re.IGNORECASE)
                for match in matches:
                    matched_text = match.group().strip()
                    confidence = 0.9
                    
                    # Special validation for dates
                    if pii_type == 'date_of_birth':
                        if not self.is_valid_date(matched_text):
                            continue
                        confidence = 0.95
                    
                    # Special validation for Aadhaar (should not be all same digits)
                    elif pii_type == 'aadhaar_number':
                        clean_number = re.sub(r'[\s\-]', '', matched_text)
                        if len(set(clean_number)) == 1:  # All same digits
                            continue
                        confidence = 0.95
                    
                    # Special validation for phone numbers
                    elif pii_type == 'phone_number':
                        clean_phone = re.sub(r'[\s\-+]', '', matched_text)
                        if len(set(clean_phone[-10:])) == 1:  # Last 10 digits are same
                            continue
                        confidence = 0.9
                    
                    detected_pii.append({
                        'type': pii_type.replace('_', ' ').title(),
                        'value': matched_text,
                        'pattern_match': True,
                        'bbox': bbox,
                        'confidence': confidence
                    })
        
        # Context-based detection (improved)
        for pii_type, keywords in self.pii_keywords.items():
            for keyword in keywords:
                if keyword in text_lower:
                    # Extract the value part after the keyword
                    keyword_pos = text_lower.find(keyword)
                    remaining_text = text_clean[keyword_pos + len(keyword):].strip()
                    
                    # Remove common separators and get the actual value
                    remaining_text = re.sub(r'^[\s:;\-\.]+', '', remaining_text)
                    
                    if remaining_text and len(remaining_text) > 1:
                        detected_pii.append({
                            'type': f'{pii_type.replace("_", " ").title()} Field',
                            'value': remaining_text,
                            'pattern_match': False,
                            'bbox': bbox,
                            'confidence': 0.7
                        })
        
        # Enhanced name detection
        if not any(word.lower() in self.non_pii_words for word in text_clean.split()):
            # Detect potential names (sequences of title case words, improved)
            name_patterns = [
                r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,3}\b',  # 2-4 title case words
                r'\b[A-Z]+\s+[A-Z]+(?:\s+[A-Z]+)?\b',  # All caps names (2-3 words)
            ]
            
            for pattern in name_patterns:
                name_matches = re.finditer(pattern, text_clean)
                for match in name_matches:
                    name = match.group().strip()
                    words = name.split()
                    
                    # Filter out non-name patterns
                    if (len(words) >= 2 and 
                        not any(word.lower() in self.non_pii_words for word in words) and
                        not re.search(r'\d', name) and  # No digits in names
                        len(name) >= 4):  # Minimum length
                        
                        detected_pii.append({
                            'type': 'Full Name',
                            'value': name,
                            'pattern_match': True,
                            'bbox': bbox,
                            'confidence': 0.8
                        })
        
        return detected_pii

    def mask_pii_on_image(self, image: np.ndarray, pii_elements: List[Dict]) -> np.ndarray:
        """Apply masking to detected PII on the image with better positioning"""
        pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_image)
        
        try:
            # Try to load a better font
            font_size = max(12, min(20, pil_image.height // 50))
            font = ImageFont.truetype("arial.ttf", font_size)
        except:
            try:
                font = ImageFont.load_default()
            except:
                font = None
        
        for pii in pii_elements:
            bbox = pii['bbox']
            
            # Convert EasyOCR bbox format to rectangle coordinates
            if len(bbox) == 4 and all(isinstance(point, (list, tuple)) for point in bbox):
                # EasyOCR format: [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
                x_coords = [point[0] for point in bbox]
                y_coords = [point[1] for point in bbox]
                x1, y1, x2, y2 = min(x_coords), min(y_coords), max(x_coords), max(y_coords)
            else:
                x1, y1, x2, y2 = bbox
            
            # Add padding and ensure coordinates are within image bounds
            padding = 3
            x1 = max(0, int(x1) - padding)
            y1 = max(0, int(y1) - padding)
            x2 = min(pil_image.width, int(x2) + padding)
            y2 = min(pil_image.height, int(y2) + padding)
            
            # Draw black rectangle with some transparency
            overlay = Image.new('RGBA', pil_image.size, (255, 255, 255, 0))
            overlay_draw = ImageDraw.Draw(overlay)
            overlay_draw.rectangle([x1, y1, x2, y2], fill=(0, 0, 0, 200))
            
            # Composite the overlay
            pil_image = Image.alpha_composite(pil_image.convert('RGBA'), overlay).convert('RGB')
            draw = ImageDraw.Draw(pil_image)
            
            # Add "MASKED" text
            mask_text = "MASKED"
            if font:
                try:
                    text_bbox = draw.textbbox((0, 0), mask_text, font=font)
                    text_width = text_bbox[2] - text_bbox[0]
                    text_height = text_bbox[3] - text_bbox[1]
                except:
                    text_width, text_height = len(mask_text) * 6, 12
            else:
                text_width, text_height = len(mask_text) * 6, 12
            
            # Center the text in the masked area
            rect_width = x2 - x1
            rect_height = y2 - y1
            
            if rect_width > text_width and rect_height > text_height:
                text_x = x1 + (rect_width - text_width) // 2
                text_y = y1 + (rect_height - text_height) // 2
                
                if font:
                    draw.text((text_x, text_y), mask_text, fill="white", font=font)
                else:
                    draw.text((text_x, text_y), mask_text, fill="white")
        
        return cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

    def process_image(self, image_bytes: bytes) -> Tuple[List[PIIElement], np.ndarray]:
        """Main processing function with improved deduplication"""
        start_time = datetime.now()
        
        nparr = np.frombuffer(image_bytes, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image is None:
            raise ValueError("Invalid image format")
        
        # Extract text with OCR
        ocr_results = self.extract_text_with_positions(image)
        
        all_pii = []
        for bbox, text, confidence in ocr_results:
            if confidence > 0.3:  # Lower threshold for better detection
                pii_elements = self.detect_pii_in_text(text, bbox)
                all_pii.extend(pii_elements)
        
        # Improved deduplication logic
        unique_pii = []
        seen_values = {}
        
        # Sort by confidence to prioritize higher confidence detections
        all_pii.sort(key=lambda x: x['confidence'], reverse=True)
        
        for pii in all_pii:
            value = pii['value'].strip()
            pii_type = pii['type']
            
            # Create a key for deduplication
            key = f"{pii_type}:{value.lower()}"
            
            if key not in seen_values:
                seen_values[key] = True
                
                # Convert bbox to coordinate dict
                bbox = pii['bbox']
                if len(bbox) == 4 and all(isinstance(point, (list, tuple)) for point in bbox):
                    x_coords = [point[0] for point in bbox]
                    y_coords = [point[1] for point in bbox]
                    coordinates = {
                        'x': int(min(x_coords)),
                        'y': int(min(y_coords)),
                        'width': int(max(x_coords) - min(x_coords)),
                        'height': int(max(y_coords) - min(y_coords))
                    }
                else:
                    coordinates = {'x': 0, 'y': 0, 'width': 0, 'height': 0}
                
                # Create appropriate mask based on PII type
                if 'date' in pii_type.lower() or 'dob' in pii_type.lower():
                    masked_value = 'XX/XX/XXXX'
                elif 'phone' in pii_type.lower() or 'mobile' in pii_type.lower():
                    masked_value = 'XXXXXXXXXX'
                elif 'aadhaar' in pii_type.lower():
                    masked_value = 'XXXX XXXX XXXX'
                elif 'email' in pii_type.lower():
                    masked_value = 'XXXXX@XXXXX.XXX'
                else:
                    masked_value = '●' * min(len(value), 10)
                
                unique_pii.append(PIIElement(
                    type=pii_type,
                    value=value,
                    confidence=round(pii['confidence'], 2),
                    coordinates=coordinates,
                    masked_value=masked_value
                ))
        
        # Apply masking to image
        masked_image = self.mask_pii_on_image(image, all_pii)
        
        processing_time = (datetime.now() - start_time).total_seconds()
        logger.info(f"Processed image in {processing_time:.2f}s, found {len(unique_pii)} unique PII elements")
        
        return unique_pii, masked_image
