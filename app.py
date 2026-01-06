import streamlit as st
import ocr_engines
import llm_helper
from PIL import Image
import io

st.set_page_config(layout="wide", page_title="OCR Comparison App")

st.title("OCR Engine Comparison")
st.markdown("Compare Tesseract, PaddleOCR, and EasyOCR on your PDF documents.")

uploaded_file = st.file_uploader("Upload a PDF file", type=["pdf"])

if uploaded_file is not None:
    # Convert PDF to images
    with st.spinner("Converting PDF to images..."):
        images = ocr_engines.convert_pdf_to_images(uploaded_file.read())
    
    if not images:
        st.error("Could not convert PDF to images.")
    else:
        st.success(f"Successfully converted PDF with {len(images)} pages.")
        
        # Page selection if multiple pages
        if len(images) > 1:
            page_number = st.slider("Select Page", 1, len(images), 1)
            current_image = images[page_number - 1]
        else:
            current_image = images[0]
            
        st.divider()
        
        # Create 4 columns
        col1, col2, col3, col4 = st.columns(4)
        
        # Column 1: Original
        with col1:
            st.header("Original")
            st.image(current_image, use_container_width=True)
            
        with col2:
            st.header("Tesseract")
            with st.spinner("Processing Tesseract..."):
                text_tess, conf_tess = ocr_engines.process_tesseract(current_image)
            st.metric("Confidence", f"{conf_tess:.2f}%")
            st.text_area("Result", text_tess, height=400)
            
            st.subheader("Formatted")
            with st.spinner("Formatting..."):
                formatted_tess = llm_helper.format_text(text_tess)
            st.markdown(formatted_tess)
            
        # Column 3: PaddleOCR
        with col3:
            st.header("PaddleOCR")
            with st.spinner("Processing PaddleOCR..."):
                text_paddle, conf_paddle = ocr_engines.process_paddle(current_image)
            st.metric("Confidence", f"{conf_paddle:.2f}%")
            st.text_area("Result", text_paddle, height=400)
            
            st.subheader("Formatted")
            with st.spinner("Formatting..."):
                formatted_paddle = llm_helper.format_text(text_paddle)
            st.markdown(formatted_paddle)
            
        # Column 4: EasyOCR
        with col4:
            st.header("EasyOCR")
            with st.spinner("Processing EasyOCR..."):
                text_easy, conf_easy = ocr_engines.process_easyocr(current_image)
            st.metric("Confidence", f"{conf_easy:.2f}%")
            st.text_area("Result", text_easy, height=400)
            
            st.subheader("Formatted")
            with st.spinner("Formatting..."):
                formatted_easy = llm_helper.format_text(text_easy)
            st.markdown(formatted_easy)

else:
    st.info("Please upload a PDF file to begin.")
