import os
import torch
import torch.nn.functional as F
from datetime import datetime

from config import *
from dataset import load_dataset
from model import UNetResNet18, UNetResNet18Small
from losses import bce_dice_loss
from utils import save_loss_curve, save_metrics_to_csv
from evaluation import evaluate_model

train_x, train_y = load_dataset(BATCH_SIZE, is_train=True)
test_x, test_y = load_dataset(BATCH_SIZE, is_train=False)

model = UNetResNet18Small().to(DEVICE)

for p in model.encoder.parameters():
    p.requires_grad = False

optimizer = torch.optim.Adam(model.parameters(), lr=LR)
loss_history = []

for epoch in range(EPOCHS):
    model.train()
    preds = model(train_x)
    train_y_resized = F.interpolate(train_y, size=preds.shape[2:], mode="nearest")

    loss = bce_dice_loss(preds, train_y_resized)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    loss_history.append(loss.item())
    print(f"Epoch [{epoch+1}/{EPOCHS}] Loss: {loss.item():.4f}")

# ---- experiment saving ----
dt = datetime.now().strftime("%Y%m%d_%H%M%S")
exp_name = f"resnet_enc_unet-lr-{LR}-ep-{EPOCHS}-{dt}"
exp_dir = Path(os.path.join(BASE_EXP_DIR, exp_name))
os.makedirs(exp_dir, exist_ok=True)

torch.save(model.state_dict(), os.path.join(exp_dir, "model.pth"))
torch.save({
    "model": model.state_dict(),
    "optimizer": optimizer.state_dict(),
    "loss_history": loss_history,
}, os.path.join(exp_dir, "checkpoint.pth"))

save_loss_curve(loss_history, exp_dir)

# ---- evaluation on test set ----
metrics = evaluate_model(model, test_x, test_y)

print(f"Final Dice: {metrics['dice']:.4f}")
print(f"Final IoU : {metrics['iou']:.4f}")

# ---- save metrics to CSV ----
metrics_csv_path = exp_dir / "evaluation.csv"
save_metrics_to_csv(metrics, metrics_csv_path)

print("Training complete. Saved to:", exp_dir)
