import os
import numpy as np
import tensorflow as tf
import const


def load_data(image_path, mask_path):
    """
    Load the image and mask (as numpy arrays) from their respective paths.
    Args:
        image_path (string): Path to images data stored in numpy array format.
        mask_path (string): Path to masks data stored in numpy array format.
    Returns:
        image (tf.Tensor): Loaded image as Tensor.
        mask (tf.Tensor): Loaded mask as Tensor.
    """
    image = np.load(image_path)
    mask = np.load(mask_path)
    image = tf.convert_to_tensor(image, dtype=tf.float32)
    mask = tf.convert_to_tensor(mask, dtype=tf.float32)

    return image, mask


def data_generator(image_dir, mask_dir):
    """
    Create a generator to yield image and mask pairs.
    Args:
        image_dir (string): Path to images data stored in numpy array format.
        mask_dir (string): Path to masks data stored in numpy array format.
    """
    image_files = sorted([os.path.join(image_dir, f) for f in os.listdir(image_dir) if f.endswith('.npy')])
    mask_files = sorted([os.path.join(mask_dir, f) for f in os.listdir(mask_dir) if f.endswith('.npy')])

    for img_path, mask_path in zip(image_files, mask_files):
        yield load_data(img_path, mask_path)


def get_dataset(image_dir, mask_dir, batch_size, data_dim=2):
    """
    Create a dataset for loaded data.
    Args:
        image_dir (string): Path to images data stored in numpy array format.
        mask_dir (string): Path to masks data stored in numpy array format.
        batch_size (int): Size of single batch.
        data_dim (int): Data dimension (2D or 3D images), possible values: [2, 3]. Default: 2
    Returns:
        dataset (tf.data.Dataset): Dataset for loading batch of samples during training.
    """

    if data_dim == 2:
        img_shape = (128, 128, 2)
        mask_shape = (128, 128, 4)
    elif data_dim == 3:
        img_shape = (128, 128, 128, 2)
        mask_shape = (128, 128, 128, 4)
    else:
        raise Exception("Wrong data dimension, should be 2 for 2D data or 3 for 3D data")

    dataset = tf.data.Dataset.from_generator(
        lambda: data_generator(image_dir, mask_dir),
        output_signature=(
            tf.TensorSpec(shape=img_shape, dtype=tf.float32),  # Image shape
            tf.TensorSpec(shape=mask_shape, dtype=tf.float32)  # Mask shape
        )
    )
    dataset = dataset.batch(batch_size).repeat().prefetch(tf.data.AUTOTUNE)

    return dataset


def get_num_of_train_samples():
    return len([name for name in os.listdir(const.TRAIN_IMAGE_DIR)])


def get_num_of_val_samples():
    return len([name for name in os.listdir(const.VAL_IMAGE_DIR)])


def get_num_of_test_samples():
    return len([name for name in os.listdir(const.TEST_IMAGE_DIR)])


def verify_dataset(data_dim=2):
    """
    Verify a dataset form.
    Args:
        data_dim (int): Data dimension (2D or 3D images), possible values: [2, 3]. Default: 2
    """

    train_dataset = get_dataset(const.TRAIN_IMAGE_DIR, const.TRAIN_MASK_DIR, const.BATCH_SIZE, data_dim)
    val_dataset = get_dataset(const.VAL_IMAGE_DIR, const.VAL_MASK_DIR, const.BATCH_SIZE, data_dim)

    # Iterate over the dataset for debugging
    for batch in train_dataset:
        images, masks = batch
        # 2D image batch shape: (32, 128, 128, 1), 2D mask batch shape: (32, 128, 128, 4)
        print("\n=== Batch summary ===\n")
        print(f"Images: tensor shape: {images.shape}, data type: {images.dtype}, rank: {images.ndim}")
        print(f"Masks: tensor shape: {masks.shape}, data type: {masks.dtype}, rank: {masks.ndim}")

        break

    print("\n=== Dataset summary ===\n")
    print("Element spec:", train_dataset.element_spec)
    print("Cardinality:", tf.data.experimental.cardinality(train_dataset))
    print("Dataset operations:", train_dataset)

    for batch in val_dataset:
        images, masks = batch
        print("\n=== Batch summary ===\n")
        print(f"Images: tensor shape: {images.shape}, data type: {images.dtype}, rank: {images.ndim}")
        print(f"Masks: tensor shape: {masks.shape}, data type: {masks.dtype}, rank: {masks.ndim}")

        break

    print("\n=== Dataset summary ===\n")
    print("Element spec:", val_dataset.element_spec)
    print("Cardinality:", tf.data.experimental.cardinality(val_dataset))
    print("Dataset operations:", val_dataset)
