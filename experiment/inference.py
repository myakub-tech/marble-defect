import os
import random
import torch
import matplotlib.pyplot as plt
from dotenv import load_dotenv, find_dotenv

try:
    from config import *
    from model import UNetResNet18Small
    from dataset import load_dataset, load_single_sample
    from inference_utils import run_inference_and_save

except ImportError:
    from experiment.config import *
    from experiment.model import UNetResNet18Small
    from experiment.dataset import load_dataset, load_single_sample
    from experiment.inference_utils import run_inference_and_save

load_dotenv(find_dotenv())

MODEL_NAME = os.getenv("MODEL_NAME")
MODEL_PATH = BASE_EXP_DIR / f"{MODEL_NAME}/model.pth"

model = UNetResNet18Small()
model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
# ---- load sample ----
test_x, test_y = load_dataset(batch_size=1, is_train=False)

image_tensor = test_x[:1]  # [1, 3, H, W]

original_image = (
    image_tensor[0].permute(1, 2, 0).numpy() * 255
).astype("uint8")

gt_mask = test_y[0, 0].numpy()

# ---- run inference ----
output_dir = Path(f"inference_outputs/{MODEL_NAME}/inference{random.randint(0,1000)}")

polygons = run_inference_and_save(
    model=model,
    image_tensor=image_tensor,
    original_image=original_image,
    gt_mask=gt_mask,
    output_dir=output_dir,
    img_size=IMG_SIZE
)

print(f"Saved inference results to {output_dir}")
print(f"Polygons found: {len(polygons)}")
