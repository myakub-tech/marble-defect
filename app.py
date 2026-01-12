import streamlit as st
from PIL import Image, ImageDraw
import io
from typing import List, Tuple

def process_image(image):
    """
    Placeholder function for AI model processing.
    Replace this with your actual AI model code.
    
    Currently adds red circles as a demonstration.
    """
    # Create a copy of the image
    processed = image.copy()
    draw = ImageDraw.Draw(processed)
    
    # Example: Draw some red circles (replace with your AI model)
    width, height = processed.size
    circles = [
        (width * 0.5, height * 0.3, 30),
        (width * 0.3, height * 0.5, 25),
        (width * 0.7, height * 0.4, 20),
        (width * 0.5, height * 0.6, 35),
    ]
    
    for x, y, radius in circles:
        draw.ellipse(
            [x - radius, y - radius, x + radius, y + radius],
            outline='red',
            width=3
        )
    
    return processed

def get_images_from_upload() -> List[Tuple[Image.Image, str]]:
    """
    Get images from file upload.
    Returns list of tuples: (image, filename)
    """
    uploaded_files = st.file_uploader(
        "Choose images...", 
        type=['png', 'jpg', 'jpeg', 'bmp', 'tiff'],
        accept_multiple_files=True,
        key="file_uploader"
    )
    
    images = []
    if uploaded_files:
        for uploaded_file in uploaded_files:
            try:
                image = Image.open(uploaded_file)
                images.append((image, uploaded_file.name))
            except Exception as e:
                st.error(f"Error loading {uploaded_file.name}: {str(e)}")
    
    return images

def get_images_from_url() -> List[Tuple[Image.Image, str]]:
    """
    Get images from URL input.
    Returns list of tuples: (image, filename)
    """
    import requests
    
    url_input = st.text_area(
        "Enter image URLs (one per line):",
        height=100,
        key="url_input"
    )
    
    images = []
    if url_input and st.button("Load from URLs", key="load_urls"):
        urls = [url.strip() for url in url_input.split('\n') if url.strip()]
        
        for url in urls:
            try:
                response = requests.get(url, timeout=10)
                response.raise_for_status()
                image = Image.open(io.BytesIO(response.content))
                filename = url.split('/')[-1] or f"url_image_{len(images)}.jpg"
                images.append((image, filename))
                st.success(f"Loaded: {filename}")
            except Exception as e:
                st.error(f"Error loading {url}: {str(e)}")
    
    return images

def get_images_from_camera() -> List[Tuple[Image.Image, str]]:
    """
    Get image from camera capture.
    Returns list of tuples: (image, filename)
    """
    camera_photo = st.camera_input("Take a photo", key="camera")
    
    images = []
    if camera_photo:
        try:
            image = Image.open(camera_photo)
            images.append((image, "camera_capture.jpg"))
        except Exception as e:
            st.error(f"Error loading camera image: {str(e)}")
    
    return images

def display_image_pair(original, processed, filename, index):
    """
    Display original and processed image side by side.
    """
    st.markdown(f"### Image {index + 1}: {filename}")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**Original Image**")
        st.image(original, use_container_width=True)
    
    with col2:
        st.markdown("**Processed Image**")
        st.image(processed, use_container_width=True)
    
    # Download button for processed image
    buf = io.BytesIO()
    processed.save(buf, format='PNG')
    byte_im = buf.getvalue()
    
    st.download_button(
        label=f"Download Processed Image",
        data=byte_im,
        file_name=f"processed_{filename}",
        mime="image/png",
        key=f"download_{index}"
    )
    
    st.divider()

def process_and_display_images(images: List[Tuple[Image.Image, str]]):
    """
    Process and display multiple images.
    """
    if not images:
        return
    
    st.success(f"Loaded {len(images)} image(s)")
    
    # Process all images
    with st.spinner('Processing images...'):
        processed_images = []
        for image, filename in images:
            processed = process_image(image)
            processed_images.append((image, processed, filename))
    
    # Display all image pairs
    st.markdown("## Results")
    for idx, (original, processed, filename) in enumerate(processed_images):
        display_image_pair(original, processed, filename, idx)

# Page configuration
st.set_page_config(
    page_title="Image Processing App",
    page_icon="🖼️",
    layout="wide"
)

# Title
st.title("Image Processing App")
st.write("Process single or multiple images using various input methods")

# Sidebar for input method selection
with st.sidebar:
    st.header("Input Method")
    input_method = st.radio(
        "Choose how to provide images:",
        ["Upload Files", "URL", "Camera"],
        key="input_method"
    )
    
    st.markdown("---")
    st.markdown("### About")
    st.info("This app processes images using an AI model and displays results side-by-side.")

# Main content area
images = []

if input_method == "Upload Files":
    st.header("📁 Upload Images")
    images = get_images_from_upload()

elif input_method == "URL":
    st.header("🔗 Load from URL")
    images = get_images_from_url()

elif input_method == "Camera":
    st.header("📷 Camera Capture")
    images = get_images_from_camera()

# Process and display images
if images:
    process_and_display_images(images)
else:
    st.info("👆 Select an input method and provide images to get started")