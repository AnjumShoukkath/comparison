import ocr_engines
from PIL import Image, ImageDraw, ImageFont
import io

def create_dummy_image():
    img = Image.new('RGB', (200, 100), color = (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.text((10,10), "Hello World", fill=(0,0,0))
    return img

def test_engines():
    print("Creating dummy image...")
    img = create_dummy_image()
    
    print("\nTesting Tesseract...")
    text, conf = ocr_engines.process_tesseract(img)
    print(f"Text: {text}, Conf: {conf}")
    
    print("\nTesting PaddleOCR...")
    text, conf = ocr_engines.process_paddle(img)
    print(f"Text: {text}, Conf: {conf}")
    
    print("\nTesting EasyOCR...")
    text, conf = ocr_engines.process_easyocr(img)
    print(f"Text: {text}, Conf: {conf}")

if __name__ == "__main__":
    test_engines()
