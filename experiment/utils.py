import os
import csv
from pathlib import Path
import matplotlib.pyplot as plt

import cv2
import numpy as np


def save_loss_curve(loss_history, exp_dir):
    path = os.path.join(exp_dir, "loss_curve.png")
    plt.figure(figsize=(6,4))
    plt.plot(loss_history)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Loss curve saved to {path}")






def save_metrics_to_csv(metrics: dict, csv_path: Path):
    """
    metrics: dict like {"dice": 0.85, "iou": 0.74}
    """

    csv_path.parent.mkdir(parents=True, exist_ok=True)

    file_exists = csv_path.exists()

    with open(csv_path, mode="a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=metrics.keys())

        if not file_exists:
            writer.writeheader()

        writer.writerow(metrics)

    print("Evaluation metrics saved to:", csv_path)




def draw_polygons_from_mask(
    image,
    mask,
    min_area=50,
    epsilon_ratio=0.01,
    color=(0, 255, 0),
    thickness=2,
    threshold=0.5
):
    if len(mask.shape) == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)

    _, binary_mask_float = cv2.threshold(mask, threshold, 1.0, cv2.THRESH_BINARY)
    mask_bin = (binary_mask_float * 255).astype(np.uint8)

    contours, _ = cv2.findContours(
        mask_bin,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    output = image.copy()
    polygons = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue

        epsilon = epsilon_ratio * cv2.arcLength(cnt, True)
        polygon = cv2.approxPolyDP(cnt, epsilon, True)

        polygons.append(polygon)

        cv2.polylines(
            output,
            [polygon],
            isClosed=True,
            color=color,
            thickness=thickness
        )

    return output, polygons
