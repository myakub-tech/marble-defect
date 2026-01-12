import torch
import torch.nn.functional as F


def evaluate_model(model, X, y, threshold=0.5):
    """
    model: trained segmentation model
    X: images tensor [B, 3, H, W]
    y: ground-truth masks [B, 1, H, W]
    """

    model.eval()

    dice_scores = []
    iou_scores = []

    with torch.no_grad():
        preds = model(X)
        preds_binary = (preds > threshold).float()

        # Resize GT masks to match output resolution
        y_resized = F.interpolate(
            y, size=preds.shape[2:], mode="nearest"
        )

        for i in range(len(X)):
            pred = preds_binary[i].view(-1)
            gt = y_resized[i].view(-1)

            intersection = (pred * gt).sum()

            dice = (2 * intersection) / (pred.sum() + gt.sum() + 1e-8)
            iou = intersection / ((pred + gt).clamp(0, 1).sum() + 1e-8)

            dice_scores.append(dice.item())
            iou_scores.append(iou.item())

    return {
        "dice": sum(dice_scores) / len(dice_scores),
        "iou": sum(iou_scores) / len(iou_scores),
    }
