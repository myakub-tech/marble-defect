import os
import shutil; from pathlib import Path

def extract_images_and_masks(base_dir):
    """
    base_dir/
        polygons/
        images/
        masks/
    """

    polygons_dir = Path(base_dir)

    images_dir = os.path.join(base_dir, "images")
    masks_dir = os.path.join(base_dir, "masks")

    # Create output folders if they don't exist
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(masks_dir, exist_ok=True)

    # Iterate over each subfolder inside polygons
    for folder_name in sorted(os.listdir(polygons_dir)):
        folder_path = os.path.join(polygons_dir, folder_name)

        if not os.path.isdir(folder_path):
            continue  # skip files

        img_src = os.path.join(folder_path, "img.png")
        mask_src = os.path.join(folder_path, "label.png")

        if not os.path.exists(img_src) or not os.path.exists(mask_src):
            print(f"⚠️ Skipping {folder_name} (missing img.png or label.png)")
            continue

        img_dst = os.path.join(images_dir, f"{folder_name}.png")
        mask_dst = os.path.join(masks_dir, f"{folder_name}.png")

        shutil.copy2(img_src, img_dst)
        shutil.copy2(mask_src, mask_dst)

        print(f"✅ Processed {folder_name}")

    print("\n🎉 Done extracting images and masks.")


# ======================
# USAGE
# ======================
if __name__ == "__main__":
    base_directory = "C:\\Users\\USER\\Projects\\Technyder\\marble-defect\\marbles"
    extract_images_and_masks(base_directory)
