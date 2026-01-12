from pathlib import Path
import cv2
import torch
import numpy as np

try:

    from utils import draw_polygons_from_mask
    from config import IMG_SIZE
except ImportError:
    from experiment.utils import draw_polygons_from_mask
    from experiment.config import IMG_SIZE




def run_inference_and_save(
    model,
    image_tensor,     # [1, 3, H, W]
    original_image,   # uint8 HWC
    output_dir: Path,
    gt_mask=None,     # optional, HW or HWC
    threshold=0.5,
    img_size=256
):
    output_dir.mkdir(parents=True, exist_ok=True)

    model.eval()
    with torch.no_grad():
        pred_128 = model(image_tensor)[0, 0].cpu().numpy()

    # Upsample prediction
    pred_mask = cv2.resize(
        pred_128,
        (img_size, img_size),
        interpolation=cv2.INTER_LINEAR
    )

    # Save original image
    cv2.imwrite(
        str(output_dir / "image.png"),
        cv2.cvtColor(original_image, cv2.COLOR_RGB2BGR)
    )

    # Save GT mask if provided
    if gt_mask is not None:
        cv2.imwrite(
            str(output_dir / "gt_mask.png"),
            (gt_mask * 255).astype(np.uint8)
        )

    # Save predicted mask
    cv2.imwrite(
        str(output_dir / "pred_mask.png"),
        (pred_mask > threshold).astype(np.uint8) * 255
    )

    # Draw polygons
    image_with_polygons, polygons = draw_polygons_from_mask(
        image=original_image,
        mask=pred_mask,
        threshold=threshold,
        min_area=10,
        epsilon_ratio=0.01,
        thickness=2
    )

    cv2.imwrite(
        str(output_dir / "image_with_polygons.png"),
        cv2.cvtColor(image_with_polygons, cv2.COLOR_RGB2BGR)
    )

    return polygons





def infer_image_and_draw_polygons(
    model,
    image,
    output_dir: Path | None = None,
    threshold=0.5,
    min_area=10,
    epsilon_ratio=0.01,
    thickness=2,
):
    """
    image:
        - Path to image OR
        - np.ndarray (H, W, 3) RGB

    output_dir:
        - If provided → saves images
        - If None → returns images only (Streamlit-friendly)

    Returns:
        dict with images and optional paths
    """

    # -------------------------
    # Load image
    # -------------------------
    if isinstance(image, (str, Path)):
        img_bgr = cv2.imread(str(image))
        if img_bgr is None:
            raise ValueError(f"Could not read image: {image}")
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    elif isinstance(image, np.ndarray):
        img_rgb = image.copy()
    else:
        raise TypeError("image must be a Path or np.ndarray")

    original_image = img_rgb.copy()
    h, w = original_image.shape[:2]

    # -------------------------
    # Preprocess for model
    # -------------------------
    img_resized = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE))
    img_norm = img_resized / 255.0
    img_chw = np.transpose(img_norm, (2, 0, 1))

    image_tensor = (
        torch.tensor(img_chw, dtype=torch.float32)
        .unsqueeze(0)
    )

    # -------------------------
    # Model inference
    # -------------------------
    model.eval()
    with torch.no_grad():
        pred_small = model(image_tensor)[0, 0].cpu().numpy()

    # Resize prediction back to original size
    pred_mask = cv2.resize(
        pred_small,
        (w, h),
        interpolation=cv2.INTER_LINEAR
    )

    # -------------------------
    # Draw polygons
    # -------------------------
    image_with_polygons, polygons = draw_polygons_from_mask(
        image=original_image,
        mask=pred_mask,
        threshold=threshold,
        min_area=min_area,
        epsilon_ratio=epsilon_ratio,
        thickness=thickness,
    )

    result = {
        "original_image": original_image,
        "predicted_mask": pred_mask,
        "image_with_polygons": image_with_polygons,
        "num_polygons": len(polygons),
    }

    # -------------------------
    # Optional saving
    # -------------------------
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)

        image_path = output_dir / "image.png"
        polygon_path = output_dir / "image_with_polygons.png"

        cv2.imwrite(
            str(image_path),
            cv2.cvtColor(original_image, cv2.COLOR_RGB2BGR)
        )
        cv2.imwrite(
            str(polygon_path),
            cv2.cvtColor(image_with_polygons, cv2.COLOR_RGB2BGR)
        )

        result["image_path"] = image_path
        result["polygon_path"] = polygon_path

    return result

