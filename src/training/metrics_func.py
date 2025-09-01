import tensorflow as tf

# ===== METRICS FUNCTIONS  ===

def dice_coeff_mean(y_true, y_pred, smooth=1e-7):
    """
    Calculate Dice Coefficient for Multi-Class Segmentation using softmax (independent classes).
    Applicable for 4-dimensional (2D images) and 5-dimensional (3D images) tensor.

    Args:
        y_true (tf.Tensor): True masks (one-hot encoded), shape: [batch_size, height, width, num_classes] or
            [batch_size, depth, height, width, num_classes].
        y_pred (tf.Tensor): Predicted masks (probabilities), shape: [batch_size, height, width, num_classes]
            or [batch_size, depth, height, width,  depth,num_classes].
        smooth (float): A very small value to avoid division by zero.
    Returns:
        dice_mean (float): Dice coefficient for multi-class segmentation.
    """

    if y_true.ndim == 5:
        axis = (1, 2, 3) # 3D segmentation
    elif y_true.ndim == 4:
        axis = (1, 2) # 2D segmentation
    else:
        raise ValueError("Input tensors y_true and y_pred must be either 4D or 5D.")

    # Convert predicted probabilities to class labels
    y_pred_labels = tf.argmax(y_pred, axis=-1)

    # Convert class labels back to one-hot encoding
    y_pred = tf.one_hot(y_pred_labels, depth=y_pred.shape[-1], dtype=tf.float32)

    intersection = tf.reduce_sum(y_true * y_pred, axis=axis)
    union = tf.reduce_sum(y_true, axis=axis) + tf.reduce_sum(y_pred, axis=axis)
    dice = (2. * intersection + smooth) / (union + smooth)

    dice_mean = tf.reduce_mean(dice, axis=0)

    return dice_mean


def dice_coeff_class(y_true, y_pred, class_index, smooth=1e-7):
    """
    Calculate Dice coefficient for a specific class.

    Args:
        y_true (tf.Tensor): Ground truth masks (one-hot encoded), shape can be:
            [batch_size, height, width, num_classes] (4D) or
            [batch_size, depth, height, width, num_classes] (5D).
        y_pred (tf.Tensor): Predicted masks (probabilities), same shape as 'y_true'.
        class_index (int): Index of the class to compute the Dice coefficient for.
        smooth (float): A small constant to avoid division by zero.

    Returns:
        dice_mean (float): Dice coefficient for the specified class (scalar).
    """
    if y_true.ndim == 5:
        axis = (1, 2, 3)  # For 3D segmentation
    elif y_true.ndim == 4:
        axis = (1, 2)     # For 2D segmentation
    else:
        raise ValueError("Input tensors y_true and y_pred must be either 4D or 5D.")

    # Convert predicted probabilities to class labels
    y_pred_labels = tf.argmax(y_pred, axis=-1)

    # Convert class labels back to one-hot encoding
    y_pred_one_hot = tf.one_hot(y_pred_labels, depth=y_pred.shape[-1], dtype=tf.float32)

    # Extract the specific class for y_true and y_pred
    y_true_class = y_true[..., class_index]
    y_pred_class = y_pred_one_hot[..., class_index]

    intersection = tf.reduce_sum(y_true_class * y_pred_class, axis=axis)
    union = tf.reduce_sum(y_true_class, axis=axis) + tf.reduce_sum(y_pred_class, axis=axis)
    dice = (2. * intersection + smooth) / (union + smooth)

    # Average across batch
    dice_mean = tf.reduce_mean(dice)

    return dice_mean


def dice_coeff_nrc(y_true, y_pred, smooth=1e-7):
    """Dice coefficient for Necrotic (class index 0)."""
    return dice_coeff_class(y_true, y_pred, class_index=0, smooth=smooth)

def dice_coeff_ed(y_true, y_pred, smooth=1e-7):
    """Dice coefficient for Edema (class index 1)."""
    return dice_coeff_class(y_true, y_pred, class_index=1, smooth=smooth)

def dice_coeff_et(y_true, y_pred, smooth=1e-7):
    """Dice coefficient for Enhancing Tumor (class index 2)."""
    return dice_coeff_class(y_true, y_pred, class_index=2, smooth=smooth)

def dice_coeff_bg(y_true, y_pred, smooth=1e-7):
    """Dice coefficient for Background (class index 3)."""
    return dice_coeff_class(y_true, y_pred, class_index=3, smooth=smooth)


def dice_coeff_cross_class(y_true, y_pred, class_index_true, class_index_pred, smooth=1e-7):
    """
    Calculate Dice coefficient between two different classes (true vs predicted).

    Args:
        y_true (tf.Tensor): Ground truth masks (one-hot encoded), shape:
            [batch_size, height, width, num_classes] (4D) or
            [batch_size, depth, height, width, num_classes] (5D).
        y_pred (tf.Tensor): Predicted masks (probabilities or logits), same shape as y_true.
        class_index_true (int): Index of ground truth class to compare.
        class_index_pred (int): Index of predicted class to compare.
        smooth (float): Smoothing factor to avoid division by zero.
    Returns:
        (float) Dice coefficient between specified classes (scalar).
    """
    if y_true.ndim == 5:
        axis = (1, 2, 3)  # 3D
    elif y_true.ndim == 4:
        axis = (1, 2)  # 2D
    else:
        raise ValueError("Input tensors must be 4D or 5D")

    # Convert predictions to one-hot labels
    y_pred_labels = tf.argmax(y_pred, axis=-1)
    y_pred_one_hot = tf.one_hot(y_pred_labels, depth=y_pred.shape[-1], dtype=tf.float32)

    # Extract specified classes
    y_true_class = y_true[..., class_index_true]
    y_pred_class = y_pred_one_hot[..., class_index_pred]

    # Calculate Dice between different classes
    intersection = tf.reduce_sum(y_true_class * y_pred_class, axis=axis)
    union = tf.reduce_sum(y_true_class, axis=axis) + tf.reduce_sum(y_pred_class, axis=axis)

    dice = (2. * intersection + smooth) / (union + smooth)
    return tf.reduce_mean(dice)

def dice_true_nrc_pred_ed(y_true, y_pred, smooth=1e-7):
    """Dice coefficient for Necrotic (class index 0)."""
    return dice_coeff_cross_class(y_true, y_pred, class_index_true=0, class_index_pred=1, smooth=smooth)

def dice_true_nrc_pred_et(y_true, y_pred, smooth=1e-7):
    """Dice coefficient for Edema (class index 1)."""
    return dice_coeff_cross_class(y_true, y_pred, class_index_true=0, class_index_pred=2, smooth=smooth)

def dice_true_nrc_pred_bg(y_true, y_pred, smooth=1e-7):
    """Dice coefficient for Enhancing Tumor (class index 2)."""
    return dice_coeff_cross_class(y_true, y_pred, class_index_true=0, class_index_pred=3, smooth=smooth)

def dice_true_ed_pred_nrc(y_true, y_pred, smooth=1e-7):
    """Dice coefficient for Background (class index 3)."""
    return dice_coeff_cross_class(y_true, y_pred, class_index_true=1, class_index_pred=0, smooth=smooth)

def dice_true_ed_pred_et(y_true, y_pred, smooth=1e-7):
    """Dice coefficient for Background (class index 3)."""
    return dice_coeff_cross_class(y_true, y_pred, class_index_true=1, class_index_pred=2, smooth=smooth)

def dice_true_ed_pred_bg(y_true, y_pred, smooth=1e-7):
    """Dice coefficient for Background (class index 3)."""
    return dice_coeff_cross_class(y_true, y_pred, class_index_true=1, class_index_pred=3, smooth=smooth)

def dice_true_et_pred_nrc(y_true, y_pred, smooth=1e-7):
    """Dice coefficient for Background (class index 3)."""
    return dice_coeff_cross_class(y_true, y_pred, class_index_true=2, class_index_pred=0, smooth=smooth)

def dice_true_et_pred_ed(y_true, y_pred, smooth=1e-7):
    """Dice coefficient for Background (class index 3)."""
    return dice_coeff_cross_class(y_true, y_pred, class_index_true=2, class_index_pred=1, smooth=smooth)

def dice_true_et_pred_bg(y_true, y_pred, smooth=1e-7):
    """Dice coefficient for Background (class index 3)."""
    return dice_coeff_cross_class(y_true, y_pred, class_index_true=2, class_index_pred=3, smooth=smooth)

def dice_true_bg_pred_nrc(y_true, y_pred, smooth=1e-7):
    """Dice coefficient for Background (class index 3)."""
    return dice_coeff_cross_class(y_true, y_pred, class_index_true=3, class_index_pred=0, smooth=smooth)

def dice_true_bg_pred_ed(y_true, y_pred, smooth=1e-7):
    """Dice coefficient for Background (class index 3)."""
    return dice_coeff_cross_class(y_true, y_pred, class_index_true=3, class_index_pred=1, smooth=smooth)

def dice_true_bg_pred_et(y_true, y_pred, smooth=1e-7):
    """Dice coefficient for Background (class index 3)."""
    return dice_coeff_cross_class(y_true, y_pred, class_index_true=3, class_index_pred=2, smooth=smooth)


class DiceCallback(tf.keras.callbacks.Callback):
    """
    Logs Dice coefficient metric values at every epoch.
    """
    def on_epoch_end(self, epoch, logs=None):
        dice_scores = logs.get('dice_coeff_mean')
        if dice_scores is not None:
            print("Dice score per epoch: ", dice_scores)


def iou_mean(y_true, y_pred, smooth=1e-7):
    """
    Calculate Intersection over Union (Jaccard index) for Multi-Class Segmentation using softmax.

    Args:
        y_true (tf.Tensor): True masks (one-hot encoded), shape: [batch_size, height, width, num_classes] or
            [batch_size, depth, height, width, num_classes].
        y_pred (tf.Tensor): Predicted masks (probabilities), shape: [batch_size, height, width, num_classes] or
            [batch_size, depth, height, width, num_classes]
        smooth (float): A small constant to avoid division by zero.
    Returns:
        iou_mean (float): IoU coefficient.
    """

    if y_true.ndim == 5:
        axis = (1, 2, 3) # 3D segmentation
    elif y_true.ndim == 4:
        axis = (1, 2) # 2D segmentation
    else:
        raise ValueError("Input tensors y_true and y_pred must be either 4D or 5D.")

    y_pred_labels = tf.argmax(y_pred, axis=-1)
    y_pred = tf.one_hot(y_pred_labels, depth=y_pred.shape[-1], dtype=tf.float32)

    intersection = tf.reduce_sum(y_true * y_pred, axis=axis)
    sum = tf.reduce_sum(y_true, axis=axis) + tf.reduce_sum(y_pred, axis=axis) - intersection
    iou = (intersection + smooth) / (sum + smooth)

    iou_mean = tf.reduce_mean(iou, axis=0)

    return iou_mean


class IoUCallback(tf.keras.callbacks.Callback):
    """
    Logs IoU coefficient metric values at every epoch.
    """
    def on_epoch_end(self, epoch, logs=None):
        iou_scores = logs.get('iou_mean')
        if iou_scores is not None:
            print("IoU score per epoch: ", iou_scores)
