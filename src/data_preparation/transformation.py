import tensorflow as tf
import numpy as np
import gc

def normalize_image(image_data):
    """
    Normalize volume or slice by min-max method
    Args:
        image_data (np.array): volume to normalize.
    """
    for idx in range(image_data.shape[-1]):
        global_min, global_max = np.min(image_data[..., idx]), np.max(image_data[..., idx])
        if global_max > global_min:
            image_data[..., idx] = (image_data[..., idx] - global_min) / (global_max - global_min)
        else:
            image_data[..., idx].fill(0.0)


def normalize_vol_images_by_slice(image_data):
    """
    Normalize slices in volume by min-max method.

    Args:
        image_data (np.array): volume to normalize
    Returns:
        images (np.array): normalized volume
    """
    for chan_idx in range (image_data.shape[-1]):
        for i in range(image_data.shape[0]):
            s_min, s_max = np.min(image_data[i, :, :, chan_idx]), np.max(image_data[i, :, :, chan_idx])
            if s_max > s_min:
                image_data[i, :, :, chan_idx] = (image_data[i, :, :, chan_idx] - s_min) / (s_max - s_min)
            else:
                image_data[i, ..., chan_idx].fill(0.0)
    return image_data


def interpolate(image_data, mask_data):
    """
    Interpolate volume (images and assigned masks) to decrease size.

    Args:
        image_data (np.array): volume (images) to interpolate
        mask_data (np.array): volume (masks) to interpolate
    Returns:
        (np.array), (np.array) : interpolated images, masks
    """
    merged_mask = mask_data[..., 0] + mask_data[..., 1] * 2 + mask_data[..., 2] * 3
    resized_image = tf.image.resize(tf.convert_to_tensor(image_data, dtype=tf.float32),
                                    [128, 128],
                                    method='area')
    resized_mask = tf.image.resize(tf.convert_to_tensor(np.expand_dims(merged_mask, axis=-1), dtype=tf.int32),
                                   [128, 128],
                                   method='nearest')
    # One-hot encoding of mask
    resized_mask_one_hot = tf.one_hot(tf.squeeze(resized_mask, axis=-1), depth=4)
    # Remove one-hot encoded background mask:
    one_hot_mask_without_bg = resized_mask_one_hot[..., 1:]

    return resized_image.numpy(), one_hot_mask_without_bg.numpy()


def transpose(image_data, mask_data):
    """
    Transpose volume (images and assigned masks).

    Args:
        image_data (np.array): volume (images) to transpose
        mask_data (np.array): volume (masks) to transpose
    Returns:
        image_transposed (np.array), mask_transposed (np.array) : transposed images, masks
    """
    image_transposed = image_data.transpose(2, 0, 1)
    mask_transposed = mask_data.transpose(2, 0, 1)

    return image_transposed, mask_transposed


def one_hot_encode(mask_data):
    """
    Apply one-hot encoding te receive binary masks.

    Args:
        mask_data (np.array): volume (masks) to encode
    Returns:
        (np.array): one-hot encoded masks
    """
    merged_mask = mask_data[..., 0] + mask_data[..., 1] * 2 + mask_data[..., 2] * 3
    mask_tensor = tf.convert_to_tensor(merged_mask, dtype=tf.int32)
    del merged_mask
    gc.collect()
    mask_one_hot = tf.one_hot(mask_tensor, depth=4)
    one_hot_mask_without_bg = mask_one_hot[..., 1:]

    return one_hot_mask_without_bg.numpy()