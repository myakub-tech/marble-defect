import torch
import torch.nn.functional as F


def dice_loss(probs, targets, smooth=1.0):
    probs = probs.contiguous().view(probs.size(0), -1)
    targets = targets.contiguous().view(targets.size(0), -1)

    intersection = (probs * targets).sum(dim=1)
    dice = (2. * intersection + smooth) / (
        probs.sum(dim=1) + targets.sum(dim=1) + smooth
    )
    return 1 - dice.mean()


def bce_dice_loss(logits, targets):
    # BCE on logits (stable)
    bce = F.binary_cross_entropy_with_logits(logits, targets)

    # Dice on probabilities
    probs = torch.sigmoid(logits)
    dice = dice_loss(probs, targets)

    return 0.7 * bce + 0.3 * dice
