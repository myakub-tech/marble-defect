import os
from datetime import datetime

def rename_images(
    folder_path,
    prefix="aigen",
    start_index=1,
    extensions=(".jpg", ".jpeg", ".png", ".bmp", ".tiff")
):
    """
    Renames image files in a folder using:
    prefix_date_serial.ext
    """

    # Current date
    date_str = datetime.now().strftime("%Y%m%d")

    # Get and sort image files
    files = sorted(
        f for f in os.listdir(folder_path)
        if f.lower().endswith(extensions)
    )

    for idx, filename in enumerate(files, start=start_index):
        old_path = os.path.join(folder_path, filename)

        ext = os.path.splitext(filename)[1].lower()
        new_name = f"{prefix}_{date_str}_{idx:04d}{ext}"
        new_path = os.path.join(folder_path, new_name)

        os.rename(old_path, new_path)
        print(f"Renamed: {filename} → {new_name}")

    print("✅ Renaming completed.")

# ======================
# USAGE
# ======================
if __name__ == "__main__":
    images_folder = "C:\\Users\\USER\\Projects\\Technyder\\marble-defect\\marbles"
    rename_images(images_folder)
