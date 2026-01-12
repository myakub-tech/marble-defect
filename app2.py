
import io
from typing import List, Tuple
from dotenv import load_dotenv, find_dotenv
import os

import streamlit as st
from PIL import Image, ImageDraw
import torch
import numpy as np

from experiment.inference_utils import infer_image_and_draw_polygons  # your existing function
from experiment.config import BASE_EXP_DIR
from experiment.model import UNetResNet18Small
from experiment.modelV1 import UNetResNet18

load_dotenv(find_dotenv())

MODEL_NAME = os.getenv("MODEL_NAME")
MODEL_PATH = BASE_EXP_DIR / f"{MODEL_NAME}/model.pth"

# Load the model once per Streamlit session using the caching API.
# Use `st.cache_resource` when available, otherwise fall back to `st.experimental_singleton`.
try:
    cache_decorator = st.cache_resource
except Exception:
    cache_decorator = st.experimental_singleton


@cache_decorator
def get_model(model_name: str = None):
    """
    Load and return the model for `model_name`. Cached per model_name by Streamlit.
    """
    model_name = model_name or os.getenv("MODEL_NAME")
    if not model_name:
        st.error("No MODEL_NAME provided (env or selection).")
        return UNetResNet18Small()

    model_path = BASE_EXP_DIR / f"{model_name}/model.pth"
    model = UNetResNet18Small()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        state = torch.load(str(model_path), map_location=device)
        model.load_state_dict(state)
        model.to(device)
        model.eval()
        st.success(f"Loaded model: {model_name} ({device})")
    except RuntimeError as e:
        model = UNetResNet18()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    except Exception as e:
        st.error(f"Failed to load model from {model_path}: {e}")
    return model


# `model` will be created after user selects from the sidebar so caching works per selection
model = None


def process_image(image: Image.Image):
    """
    Streamlit-facing wrapper.

    Input:
        PIL.Image

    Output:
        PIL.Image with polygons drawn
    """

    # Convert PIL → numpy (RGB)
    image_np = np.array(image.convert("RGB"))

    # Call existing inference utility
    result = infer_image_and_draw_polygons(
        model=model,          # global or injected
        image=image_np,
        output_dir=None,      # Streamlit → no disk I/O
    )

    # Convert result back to PIL
    image_with_polygons = Image.fromarray(
        result["image_with_polygons"]
    )

    return image_with_polygons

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

def get_images_from_s3_folder(bucket_url: str) -> List[Tuple[Image.Image, str]]:
    """
    Get all images from an S3 bucket folder.
    Handles both s3:// and https:// URLs.
    """
    import boto3
    from botocore import UNSIGNED
    from botocore.config import Config
    import requests
    
    images = []
    
    try:
        # Parse S3 URL
        if bucket_url.startswith('s3://'):
            # Format: s3://bucket-name/prefix/
            parts = bucket_url.replace('s3://', '').split('/', 1)
            bucket_name = parts[0]
            prefix = parts[1] if len(parts) > 1 else ''
            
            # Use boto3 to list objects (anonymous access)
            s3 = boto3.client('s3', config=Config(signature_version=UNSIGNED))
            
            response = s3.list_objects_v2(Bucket=bucket_name, Prefix=prefix)
            
            if 'Contents' in response:
                for obj in response['Contents']:
                    key = obj['Key']
                    # Check if it's an image file
                    if key.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.gif')):
                        # Download the image
                        img_data = s3.get_object(Bucket=bucket_name, Key=key)
                        image = Image.open(io.BytesIO(img_data['Body'].read()))
                        filename = key.split('/')[-1]
                        images.append((image, filename))
                        st.success(f"Loaded from S3: {filename}")
        
        elif 'amazonaws.com' in bucket_url or 's3' in bucket_url.lower():
            # Try to parse as HTTPS S3 URL
            # Format: https://bucket-name.s3.region.amazonaws.com/prefix/
            st.warning("For S3 HTTPS URLs, please provide individual file URLs or use s3:// format for folders")
            
    except Exception as e:
        st.error(f"Error accessing S3 bucket: {str(e)}")
        st.info("💡 Tip: Ensure the S3 bucket has public read access or configure AWS credentials")
    
    return images

def get_images_from_google_drive(drive_url: str) -> List[Tuple[Image.Image, str]]:
    """
    Get images from Google Drive folder or file.
    Handles shared folder and file links.
    """
    import requests
    import re
    
    images = []
    
    try:
        # Extract folder or file ID from URL
        folder_match = re.search(r'/folders/([a-zA-Z0-9_-]+)', drive_url)
        file_match = re.search(r'/file/d/([a-zA-Z0-9_-]+)', drive_url) or re.search(r'id=([a-zA-Z0-9_-]+)', drive_url)
        
        if file_match:
            # Single file
            file_id = file_match.group(1)
            download_url = f"https://drive.google.com/uc?export=download&id={file_id}"
            
            try:
                response = requests.get(download_url, timeout=30)
                response.raise_for_status()
                image = Image.open(io.BytesIO(response.content))
                images.append((image, f"gdrive_{file_id}.jpg"))
                st.success(f"Loaded from Google Drive")
            except Exception as e:
                st.error(f"Error loading file: {str(e)}")
        
        elif folder_match:
            st.warning("⚠️ Google Drive folder listing requires API authentication.")
            st.info("""
            **To load from Google Drive folders:**
            1. Use Google Drive API with OAuth credentials, OR
            2. Make files publicly accessible and provide individual file links, OR
            3. Use the file uploader after downloading files locally
            """)
        else:
            st.error("Invalid Google Drive URL. Please provide a valid file or folder link.")
            
    except Exception as e:
        st.error(f"Error accessing Google Drive: {str(e)}")
    
    return images

def get_images_from_dropbox(dropbox_url: str) -> List[Tuple[Image.Image, str]]:
    """
    Get images from Dropbox shared link.
    Handles both file and folder links.
    """
    import requests
    import re
    
    images = []
    
    try:
        # Convert Dropbox URL to direct download link
        if 'dropbox.com' in dropbox_url:
            # For shared links, change dl=0 to dl=1 for direct download
            if '?dl=0' in dropbox_url:
                direct_url = dropbox_url.replace('?dl=0', '?dl=1')
            elif '?dl=1' not in dropbox_url:
                separator = '&' if '?' in dropbox_url else '?'
                direct_url = f"{dropbox_url}{separator}dl=1"
            else:
                direct_url = dropbox_url
            
            # Check if it's a folder or file
            if '/sh/' in dropbox_url or '/scl/fo/' in dropbox_url:
                # Folder link
                st.warning("⚠️ Dropbox folder listing requires API authentication.")
                st.info("""
                **To load from Dropbox folders:**
                1. Use Dropbox API with access token, OR
                2. Share individual files and provide their links, OR
                3. Download the folder and use the file uploader
                
                **For individual files:** Use the direct file share link
                """)
            else:
                # File link - try to download
                try:
                    response = requests.get(direct_url, timeout=30)
                    response.raise_for_status()
                    image = Image.open(io.BytesIO(response.content))
                    filename = dropbox_url.split('/')[-1].split('?')[0] or 'dropbox_image.jpg'
                    images.append((image, filename))
                    st.success(f"Loaded from Dropbox: {filename}")
                except Exception as e:
                    st.error(f"Error loading file: {str(e)}")
                    st.info("💡 Make sure the Dropbox link is publicly accessible")
        else:
            st.error("Invalid Dropbox URL")
            
    except Exception as e:
        st.error(f"Error accessing Dropbox: {str(e)}")
    
    return images

def get_images_from_url() -> List[Tuple[Image.Image, str]]:
    """
    Get images from URL input, S3 bucket, Google Drive, or Dropbox.
    Returns list of tuples: (image, filename)
    """
    import requests
    
    st.markdown("**Option 1: Direct Image URLs**")
    url_input = st.text_area(
        "Enter image URLs (one per line):",
        height=80,
        key="url_input",
        placeholder="https://example.com/image1.jpg\nhttps://example.com/image2.png"
    )
    
    st.markdown("**Option 2: Cloud Storage**")
    
    col1, col2 = st.columns(2)
    
    with col1:
        s3_input = st.text_input(
            "S3 Bucket URL:",
            key="s3_input",
            placeholder="s3://bucket-name/folder/"
        )
        
        gdrive_input = st.text_input(
            "Google Drive Link:",
            key="gdrive_input",
            placeholder="https://drive.google.com/file/d/..."
        )
    
    with col2:
        dropbox_input = st.text_input(
            "Dropbox Link:",
            key="dropbox_input",
            placeholder="https://www.dropbox.com/s/..."
        )
    
    # Buttons
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        load_urls_btn = st.button("Load URLs", key="load_urls")
    with col2:
        load_s3_btn = st.button("Load S3", key="load_s3")
    with col3:
        load_gdrive_btn = st.button("Load GDrive", key="load_gdrive")
    with col4:
        load_dropbox_btn = st.button("Load Dropbox", key="load_dropbox")
    
    images = []
    
    # Load from direct URLs
    if url_input and load_urls_btn:
        urls = [url.strip() for url in url_input.split('\n') if url.strip()]
        
        for url in urls:
            try:
                response = requests.get(url, timeout=10)
                response.raise_for_status()
                image = Image.open(io.BytesIO(response.content))
                filename = url.split('/')[-1].split('?')[0] or f"url_image_{len(images)}.jpg"
                images.append((image, filename))
                st.success(f"Loaded: {filename}")
            except Exception as e:
                st.error(f"Error loading {url}: {str(e)}")
    
    # Load from S3 bucket
    if s3_input and load_s3_btn:
        s3_images = get_images_from_s3_folder(s3_input)
        images.extend(s3_images)
    
    # Load from Google Drive
    if gdrive_input and load_gdrive_btn:
        gdrive_images = get_images_from_google_drive(gdrive_input)
        images.extend(gdrive_images)
    
    # Load from Dropbox
    if dropbox_input and load_dropbox_btn:
        dropbox_images = get_images_from_dropbox(dropbox_input)
        images.extend(dropbox_images)
    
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
st.title("Marble Slab Defect Detection System — Technyder Inc.")
st.write("Inspect marble slab images for defects using image segmentation under the hood")

# Sidebar for input method selection
with st.sidebar:
    st.header("Input Method")
    input_method = st.radio(
        "Choose how to provide images:",
        ["Upload Files", "URL", "Camera"],
        key="input_method"
    )

    # Model selection: list available experiment folders
    st.markdown("### Model Selection")
    try:
        experiments = [p.name for p in BASE_EXP_DIR.iterdir() if p.is_dir()]
        experiments.sort()
    except Exception:
        experiments = []

    default_model = MODEL_NAME if MODEL_NAME in experiments else (experiments[0] if experiments else None)
    if experiments:
        selected_model = st.selectbox("Choose model:", options=experiments, index=experiments.index(default_model) if default_model in experiments else 0)
    else:
        st.warning("No experiment folders found under BASE_EXP_DIR")
        selected_model = None

    # Load the selected model (cached per model name)
    if selected_model:
        model = get_model(selected_model)
        # update MODEL_NAME/MODEL_PATH variables so elsewhere in the app they reflect the selection
        MODEL_NAME = selected_model
        MODEL_PATH = BASE_EXP_DIR / f"{MODEL_NAME}/model.pth"

    st.markdown("Active model: **`{}`**".format(MODEL_NAME if MODEL_NAME else "Not Loaded"))
    st.markdown("---")
    st.markdown("### About")
    st.info("Created by Technyder Inc. This system detects defects in marble slabs using image segmentation under the hood.")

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