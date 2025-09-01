import tensorflow as tf
from tensorflow.keras.callbacks import Callback

# ===== LOSS FUNCTIONS  =====

def calculate_dice_loss(y_true, y_pred, smooth=1e-7):
    """
    Calculate Dice loss for 4-dimensional (2D images) and 5-dimensional (3D images) tensor.

    Args:
        y_true (tf.Tensor): Tensor representing true (ground truth) samples.
        y_pred (tf.Tensor): Tensor representing predicted samples.
        smooth (float): Very small value for avoiding division by 0. Default: 1e-7.
    Returns:
        dice_loss (float): Value of Dice loss.
    """

    if y_true.ndim == 5:
        axis = (1, 2, 3) # 3D segmentation
    elif y_true.ndim == 4:
        axis = (1, 2) # 2D segmentation
    else:
        raise ValueError("Input tensors y_true and y_pred must be either 4D or 5D.")

    # Keep only tumor classes (0, 1, 2)
    y_true = y_true[..., :-1]
    y_pred = y_pred[..., :-1]

    intersection = tf.reduce_sum(y_true * y_pred, axis=axis)
    union = tf.reduce_sum(y_true, axis=axis) + tf.reduce_sum(y_pred, axis=axis)
    dice = (2. * intersection + smooth) / (union + smooth)

    dice_loss = 1.0 - tf.reduce_mean(dice, axis=-1) # Average across classes
    dice_loss = tf.reduce_mean(dice_loss) # Average across batch

    return dice_loss


def calculate_combined_bce_dice_loss(y_true, y_pred, alpha=0.8):
    """
    Calculate combined Dice loss and Binary Cross Entropy.
    Applicable for 4-dimensional (2D images) and 5-dimensional (3D images) tensor.

    Args:
        y_true (tf.Tensor): Tensor representing true (ground truth) samples.
        y_pred (tf.Tensor): Tensor representing predicted samples.
        alpha (float): Weight factor for contribution of BCE loss functions.
    Returns:
        dice_loss (float): Value of summation Dice loss and BCE loss.
    """
    bce = tf.reduce_mean(tf.keras.losses.binary_crossentropy(y_true, y_pred))
    dice = calculate_dice_loss(y_true, y_pred)
    return alpha * bce + (1 - alpha) * dice


def calculate_combined_cce_dice_loss(y_true, y_pred, alpha=0.8):
    """
    Calculate combined Dice loss and Categorical Cross Entropy.
    Applicable for 4-dimensional (2D images) and 5-dimensional (3D images) tensor.

    Args:
        y_true (tf.Tensor): Tensor representing true (ground truth) samples.
        y_pred (tf.Tensor): Tensor representing predicted samples.
        alpha (float): Weight factor for contribution of CCE loss functions.
    Returns:
        dice_loss (float): Value of summation Dice loss and CCE loss.
    """
    cce = tf.reduce_mean(tf.keras.losses.categorical_crossentropy(y_true, y_pred))
    dice = calculate_dice_loss(y_true, y_pred)
    return alpha * cce + (1 - alpha) * dice


# Categorical Focal Cross Entropy
focal_crossentropy_loss = tf.keras.losses.CategoricalFocalCrossentropy(alpha=[0.429, 0.148, 0.421, 0.002], gamma=2.0)


def calculate_combined_fce_dice_loss(y_true, y_pred, alpha=0.8):
    """
    Calculate combined Dice loss and Categorical Focal Cross Entropy.
    Applicable for 4-dimensional (2D images) and 5-dimensional (3D images) tensor.

    Args:
        y_true (tf.Tensor): Tensor representing true (ground truth) samples.
        y_pred (tf.Tensor): Tensor representing predicted samples.
        alpha (float): Weight factor for contribution of FCE loss functions.
    Returns:
        dice_loss (float): Value of summation Dice loss and FCE loss.
    """
    fce = tf.reduce_mean(focal_crossentropy_loss(y_true, y_pred))
    dice = calculate_dice_loss(y_true, y_pred)
    return alpha * fce + (1 - alpha) * dice


# Not used
class DiceCoefficient(tf.keras.metrics.Metric):
    """
    Calculate Dice coefficient metric.
    """

    def __init__(self, name="dice_coefficient", **kwargs):
        super().__init__(name=name, **kwargs)
        self.smooth = 1e-7

    def update_state(self, y_true, y_pred, sample_weight=None):
        intersection = tf.reduce_sum(y_true * y_pred, axis=(1, 2))
        union = tf.reduce_sum(y_true, axis=(1, 2)) + tf.reduce_sum(y_pred, axis=(1, 2))
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        self.dice = tf.reduce_mean(dice)

    def result(self):
        return self.dice

    def get_config(self):
        return {"smooth": self.smooth}

    @classmethod
    def from_config(cls, config):
        return cls(**config)


# === LOSS MONITOR CALLBACKS ===

class LossMonitor(tf.keras.callbacks.Callback):
    """
    Logs Loss value at every epoch.
    """

    def __init__(self, every_n_epochs=1):
        super(LossMonitor, self).__init__()
        self.every_n_epochs = every_n_epochs

    def on_epoch_end(self, epoch, logs=None):
        if (epoch + 1) % self.every_n_epochs == 0:
            print(f"Logs: {logs}")
            loss = logs.get('loss')
            print(f"Epoch {epoch + 1}: Loss = {loss:.4f}")
