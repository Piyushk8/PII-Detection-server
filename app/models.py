from pydantic import BaseModel
from typing import List, Dict, Tuple, Optional

class PIIElement(BaseModel):
    type: str
    value: str
    confidence: float
    coordinates: Dict[str, int]
    masked_value: str

class PIIDetectionResponse(BaseModel):
    detected_pii: List[PIIElement]
    total_elements: int
    processing_time: float
