import matplotlib.pyplot as plt
import json
import numpy as np

def show_training_history(history_file, model="Model"):
    """
    Visualize training history including 3 plots:
        Loss-epoch graph,
        Dice coefficient-epoch graph,
        IoU coefficient-epoch graph.
    All of them represent values obtained from training dataset and validation dataset.

    Args:
        history_file (string): Path to JSON file containing history.
        model (string): Model's name to show on figure.
    """

    with open(history_file, 'r') as f:
        history = json.load(f)

    train_loss = history.get("loss")
    val_loss = history.get("val_loss")
    dice_coeff_mean = history.get("dice_coeff_mean")
    val_dice_coeff_mean = history.get("val_dice_coeff_mean")
    iou_mean = history.get("iou_mean")
    val_iou_mean = history.get("val_iou_mean")
    min_val_loss = min(val_loss)
    max_loss = max([max(val_loss), max(train_loss)])
    max_dice = max([max(dice_coeff_mean), max(val_dice_coeff_mean)])
    max_iou = max([max(iou_mean), max(val_iou_mean)])
    min_val_loss_idx = val_loss.index(min(val_loss))
    target_epoch = min_val_loss_idx + 1
    target_train_loss = train_loss[min_val_loss_idx]
    target_train_dice = dice_coeff_mean[min_val_loss_idx]
    target_val_dice = val_dice_coeff_mean[min_val_loss_idx]
    target_iou = iou_mean[min_val_loss_idx]
    target_val_iou = val_iou_mean[min_val_loss_idx]

    epochs = range(1, len(train_loss) + 1)

    def round_to_0_05(x):
        return round(x / 0.05) * 0.05

    fig, ax_loss = plt.subplots(figsize=(12, 9))
    plt.subplots_adjust(left=0.07, right=0.97, top=0.92, bottom=0.07)
    fig.suptitle(f"{model}: Loss", ha='center', fontweight='bold', fontsize=16)

    ax_loss.plot(epochs, train_loss, label="Training loss")
    ax_loss.plot(epochs, val_loss, label="Validation loss")
    ax_loss.axvline(x=target_epoch, color='r', linewidth=0.8, alpha=0.6)

    ax_loss.plot(target_epoch, min_val_loss, 'o', color='red', markersize=3)
    ax_loss.text(target_epoch, min_val_loss, f"{min_val_loss:.4f}", fontsize=10, rotation=25, ha='center',
                 va='bottom', fontweight='bold')
    ax_loss.plot(target_epoch, target_train_loss, 'o', color='red', markersize=3)
    ax_loss.text(target_epoch, target_train_loss, f"{target_train_loss:.4f}", fontsize=10, rotation=25, ha='left',
                 va='top', fontweight='bold')

    ax_loss.grid(color='gray', linestyle='--', linewidth=0.3, alpha=0.7)
    ax_loss.set_xlabel('Epochs', fontsize=14)
    ax_loss.set_xticks(list(range(1, len(epochs), 3)))
    ax_loss.set_yticks(list(np.arange(0.05, round_to_0_05(max_loss) + 0.05, 0.05)))
    ax_loss.set_ylabel('Loss', fontsize=14)
    ax_loss.legend(fontsize=12)

    plt.show()

    ### Dice plot ###
    fig, ax_dice = plt.subplots(figsize=(12, 9))
    plt.subplots_adjust(left=0.07, right=0.97, top=0.92, bottom=0.07)
    fig.suptitle(f"{model}: Dice Coefficient", ha='center', fontweight='bold', fontsize=16)

    ax_dice.plot(epochs, dice_coeff_mean, label="Training Dice coeff")
    ax_dice.plot(epochs, val_dice_coeff_mean, label="Validation Dice coeff")

    ax_dice.axvline(x=target_epoch, color='r', linewidth=0.8, alpha=0.6)

    ax_dice.plot(target_epoch, target_val_dice, 'o', color='red', markersize=3)
    ax_dice.text(target_epoch, target_val_dice, f"{target_val_dice:.4f}", fontsize=10, rotation=25, ha='center',
                 va='top', fontweight='bold')
    ax_dice.plot(target_epoch, target_train_dice, 'o', color='red', markersize=3)
    ax_dice.text(target_epoch, target_train_dice, f"{target_train_dice:.4f}", fontsize=10, rotation=25, ha='left',
                 va='bottom', fontweight='bold')

    ax_dice.grid(color='gray', linestyle='--', linewidth=0.3, alpha=0.7)
    ax_dice.set_xlabel('Epochs', fontsize=14)
    ax_dice.set_yticks(list(np.arange(0.05, round_to_0_05(max_dice) + 0.05, 0.05)))
    ax_dice.set_xticks(list(range(1, len(epochs), 3)))
    ax_dice.set_ylabel('Dice Coefficient', fontsize=14)
    ax_dice.legend(fontsize=12)

    plt.show()

    ### IoU plot ###
    fig, ax_iou = plt.subplots(figsize=(12, 9))
    plt.subplots_adjust(left=0.07, right=0.97, top=0.92, bottom=0.07)
    fig.suptitle(f"{model}: IoU", ha='center', fontweight='bold', fontsize=16)

    ax_iou.plot(epochs, iou_mean, label="Training IoU")
    ax_iou.plot(epochs, val_iou_mean, label="Validation IoU")

    ax_iou.axvline(x=target_epoch, color='r', linewidth=0.8, alpha=0.6)

    ax_iou.plot(target_epoch, target_val_iou, 'o', color='red', markersize=3)
    ax_iou.text(target_epoch, target_val_iou, f"{target_val_iou:.4f}", fontsize=10, rotation=25, ha='center',
                 va='top', fontweight='bold')
    ax_iou.plot(target_epoch, target_iou, 'o', color='red', markersize=3)
    ax_iou.text(target_epoch, target_iou, f"{target_iou:.4f}", fontsize=10, rotation=25, ha='left',
                 va='bottom', fontweight='bold')

    ax_iou.grid(color='gray', linestyle='--', linewidth=0.5, alpha=0.7)
    ax_iou.set_xlabel('Epochs', fontsize=14)
    ax_iou.set_yticks(list(np.arange(0.05, round_to_0_05(max_iou) + 0.05, 0.05)))
    ax_iou.set_xticks(list(range(1, len(epochs), 3)))
    ax_iou.set_ylabel('IoU', fontsize=14)
    ax_iou.legend(fontsize=12)

    plt.show()