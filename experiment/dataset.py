import os
import cv2
import torch
import numpy as np
from sklearn.model_selection import train_test_split
from config import IMG_SIZE, TRAIN_IMAGE_DIR, TRAIN_MASK_DIR, TEST_IMAGE_DIR, TEST_MASK_DIR
from pathlib import Path

def load_dataset(batch_size, is_train=True):
    if is_train:
        IMAGE_DIR = TRAIN_IMAGE_DIR
        MASK_DIR = TRAIN_MASK_DIR
    else:
        IMAGE_DIR = TEST_IMAGE_DIR
        MASK_DIR = TEST_MASK_DIR

    image_files = sorted(os.listdir(IMAGE_DIR))[:batch_size]

    images, masks = [], []

    for fname in image_files:
        img = cv2.imread(os.path.join(IMAGE_DIR, fname))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img = img / 255.0
        img = np.transpose(img, (2, 0, 1))
        images.append(img)

        mask_fname = fname.replace(".jpg", ".png")
        mask = cv2.imread(os.path.join(MASK_DIR, mask_fname), cv2.IMREAD_GRAYSCALE)
        mask = cv2.resize(mask, (IMG_SIZE, IMG_SIZE))
        mask = (mask > 0).astype(np.float32)
        masks.append(mask[None, ...])

    X = torch.tensor(np.array(images), dtype=torch.float32)
    y = torch.tensor(np.array(masks), dtype=torch.float32)

    # return train_test_split(X, y, test_size=0.2, random_state=42)
    return X, y




def load_single_sample(index=0):
    image_files = sorted(list(TEST_IMAGE_DIR.iterdir()))
    fname = image_files[index]

    # image
    img = cv2.imread(str(fname))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img_norm = img / 255.0
    img_chw = np.transpose(img_norm, (2, 0, 1))

    image_tensor = torch.tensor(img_chw, dtype=torch.float32).unsqueeze(0)

    # optional GT mask
    mask_path = TEST_MASK_DIR / fname.name.replace(".jpg", ".png")
    gt_mask = None
    if mask_path.exists():
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        mask = cv2.resize(mask, (IMG_SIZE, IMG_SIZE))
        gt_mask = (mask > 0).astype(np.float32)

    return image_tensor, img, gt_mask
