import pytesseract
from paddleocr import PaddleOCR
import easyocr
from pdf2image import convert_from_bytes
import numpy as np
from PIL import Image
import io

# Initialize OCR engines globally to avoid reloading them on every call if possible,
# but for Streamlit, caching is better handled in app.py. 
# However, EasyOCR and PaddleOCR load models, so we might want to load them once.
# For now, I will instantiate them inside the functions or let Streamlit cache the resource.

def convert_pdf_to_images(pdf_bytes):
    """
    Convert PDF bytes to a list of PIL Images.
    """
    try:
        images = convert_from_bytes(pdf_bytes)
        return images
    except Exception as e:
        print(f"Error converting PDF to images: {e}")
        return []

def process_tesseract(image):
    """
    Process image with Tesseract OCR.
    Returns text and average confidence.
    """
    try:
        # Get data including confidence
        data = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)
        text = " ".join([word for word in data['text'] if word.strip() != ''])
        
        # Calculate average confidence of non-empty words
        confidences = [int(conf) for i, conf in enumerate(data['conf']) if data['text'][i].strip() != '']
        avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0
        
        return text, avg_confidence
    except Exception as e:
        return f"Error: {str(e)}", 0.0

def process_paddle(image):
    """
    Process image with PaddleOCR.
    Returns text and average confidence.
    """
    try:
        # PaddleOCR expects numpy array
        img_np = np.array(image)
        ocr = PaddleOCR(use_angle_cls=True, lang='en')
        result = ocr.ocr(img_np)
        # Check if result is a list containing a dict (new format)
        if result and isinstance(result[0], dict):
            res_dict = result[0]
            text_list = res_dict.get('rec_texts', [])
            confidences = res_dict.get('rec_scores', [])
        else:
            # Old format: list of lists
            text_list = []
            confidences = []
            
            for line in result[0]:
                text_list.append(line[1][0])
                confidences.append(line[1][1])
            
        text = "\n".join(text_list)
        # confidences might be numpy floats, convert to standard float
        avg_confidence = (sum(confidences) / len(confidences)) * 100 if confidences else 0.0
        
        return text, float(avg_confidence)
    except Exception as e:
        return f"Error: {str(e)}", 0.0

def process_easyocr(image):
    """
    Process image with EasyOCR.
    Returns text and average confidence.
    """
    try:
        # EasyOCR expects numpy array or file path
        img_np = np.array(image)
        reader = easyocr.Reader(['en'], gpu=False) # Explicitly use CPU as requested
        result = reader.readtext(img_np)
        
        text_list = []
        confidences = []
        
        for (bbox, text, prob) in result:
            text_list.append(text)
            confidences.append(prob)
            
        text = "\n".join(text_list)
        avg_confidence = (sum(confidences) / len(confidences)) * 100 if confidences else 0.0
        
        return text, avg_confidence
    except Exception as e:
        return f"Error: {str(e)}", 0.0
