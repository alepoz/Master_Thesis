import gc
import os
import numpy as np
from random import Random
import tensorflow_addons as tfa

import const as const
from image_loader import load_volumes_multiprocessing

# Define split proportions
TRAIN_SPLIT = 0.8 # Training data (80%)
VAL_SPLIT = 0.1  # Validation data (10%)
TEST_SPLIT = 0.1  # Test data (remaining 10%)


### PREPARATION OF 2D DATA ###

def prepare_slice_data_in_individual_npy_files(path=const.DATASET_2D_PATH):
    """
    Function to load .h5 data, process them and save each image array and mask array as single .npy file.

    Args:
        path (string): dataset path of input data, also path were output data are be stored
    """
    assert TRAIN_SPLIT + VAL_SPLIT + TEST_SPLIT == 1.0

    # Get volume images and prepare in multiple processes
    volumes = load_volumes_multiprocessing(const.VOL_NUM, 5)

    images, masks = [], []
    for vol in volumes:
        for slice in vol.slices:
            images.append(slice.image_data)
            masks.append(slice.mask_data)

    del volumes
    gc.collect()

    # Shuffle indices of arrays
    samples_num = len(images)
    print('Number of samples:' + str(samples_num))
    slice_indices = list(range(samples_num))
    Random(42).shuffle(slice_indices)

    # Get split indices
    train_end = int(samples_num * TRAIN_SPLIT)
    val_end = train_end + int(samples_num * VAL_SPLIT)

    for i, slice_idx in enumerate(slice_indices):
        image, mask = images[slice_idx], masks[slice_idx]
        if i < train_end:
            np.save(path + "/train_data/images/" + str(i) + "_image.npy", image)
            np.save(path + "/train_data/masks/" + str(i) + "_mask.npy", mask.astype(np.uint8))
        elif i < val_end:
            np.save(path + "/val_data/images/" + str(i) + "_image.npy", image)
            np.save(path + "/val_data/masks/" + str(i) + "_mask.npy", mask.astype(np.uint8))
        else:
            np.save(path + "/test_data/images/" + str(i) + "_image.npy", image)
            np.save(path + "/test_data/masks/" + str(i) + "_mask.npy", mask.astype(np.uint8))


### PREPARATION OF 3D DATA ###

def prepare_volume_data_in_individual_npy_files(path=const.DATASET_3D_PATH):
    """
    Function to load .h5 data, process them and save each volume as image arrays and mask arrays in single .npy files.

    Args:
        path (string): dataset path of input data, also path were output data are be stored
    """
    assert TRAIN_SPLIT + VAL_SPLIT + TEST_SPLIT == 1.0

    # Get volume images and prepare in multiple processes
    volumes = load_volumes_multiprocessing(const.VOL_NUM, 5)

    vols_images, vols_masks = [], []
    for vol in volumes:
        images, masks = [], []
        for slice in vol.slices:
            images.append(slice.image_data)
            masks.append(slice.mask_data)
        vols_images.append(np.array(images))
        vols_masks.append(np.array(masks))
        del images
        del masks
        gc.collect()

    del volumes
    gc.collect()

    print("Volume images length: ", len(vols_images), " Volume masks length: ", len(vols_masks))
    print("Volume images shape: ", vols_images[0].shape, " Volume masks shape: ", vols_masks[0].shape)

    # Shuffle indices of arrays
    samples_num = len(vols_images)
    print('Number of samples: ' + str(samples_num))
    volume_indices = list(range(samples_num))
    Random(42).shuffle(volume_indices)

    # Get split indices
    train_end = int(samples_num * TRAIN_SPLIT)
    val_end = train_end + int(samples_num * VAL_SPLIT)

    for i, volume_idx in enumerate(volume_indices):
        vol_image, vol_mask = vols_images[volume_idx], vols_masks[volume_idx]
        if i < train_end:
            np.save(path + "/train_data/images/" + str(i) + "_vol_images.npy", vol_image)
            np.save(path + "/train_data/masks/" + str(i) + "_vol_masks.npy", vol_mask.astype(np.uint8))
        elif i < val_end:
            np.save(path + "/val_data/images/" + str(i) + "_vol_images.npy", vol_image)
            np.save(path + "/val_data/masks/" + str(i) + "_vol__masks.npy", vol_mask.astype(np.uint8))
        else:
            np.save(path + "/test_data/images/" + str(i) + "_vol_images.npy", vol_image)
            np.save(path + "/test_data/masks/" + str(i) + "_vol_masks.npy", vol_mask.astype(np.uint8))



### MODIFY DATA ###

def add_background_mask(src_path, dst_path, dim=2):
    """
    Load masks as numpy array and add additional layer to 3rd dimension which represent binary background. Save masks.

    Args:
        src_path (string): path of input data
        dst_path (string): path of output data
        dim (int): data dimension (2 or 3 means '2D' or '3D' data)
    """
    file_list = []
    for file in os.listdir(src_path):
        filename = os.fsdecode(file)
        if filename.endswith(".npy"):
            file_list.append(os.path.join(src_path, filename))

    for file in file_list:
        filename = os.path.split(file)[-1]
        masks_array = np.load(file)
        if dim == 2:
            tumor = masks_array[:, :, 0] + masks_array[:, :, 1] + masks_array[:, :, 2]
            background = np.zeros((128, 128, 1))
        elif dim == 3:
            tumor = masks_array[:, :, :, 0] + masks_array[:, :, :, 1] + masks_array[:, :, :, 2]
            background = np.zeros((128, 128, 128, 1))
        else:
            return Exception("Wrong dimension")
        background[tumor == 0] = 1
        new_masks = np.concatenate((masks_array, background), axis=-1)
        np.save(dst_path + '/' + filename, new_masks)


def change_numpy_type(path, dtype):
    """
    Load numpy arrays and change their values type. Save modified arrays.

    Args:
        path (string): path of input and output data
        dtype (string): target type of array
    """
    file_list = []
    for file in os.listdir(path):
        filename = os.fsdecode(file)
        if filename.endswith(".npy"):
            file_list.append(os.path.join(path, filename))

    for file in file_list:
        filename = os.path.split(file)[-1]
        array = np.load(file)
        array = array.astype(dtype)
        np.save(path + '/' + filename, array)



### DATA AUGMENTATION ###

def rotate_image_tf(image, angle, interpol_method):
    """
    Rotate image by given angle.

    Args:
        image (np.array): image to rotate
        angle (int): rotation angle in degrees
        interpol_method (string): interpolation method used in rotation
    Returns:
        (np.array): rotated image
    """
    angle_rad = np.deg2rad(angle)
    return tfa.image.rotate(image, angle_rad, interpolation=interpol_method)


def draw_angle():
    """
    Draw angle from scope (-15, -5) U (5, 15).

    Returns:
        (int): angle
    """
    angles = [np.random.uniform(-15, -5), np.random.uniform(5, 15)]
    return int(np.random.choice(angles))


def augment_image(image, mask):
    """
    Transform image and assigned mask to generate new ones.

    Args:
        image (np.array): image
        mask (np.array): mask
    Returns:
        image (np.array): transformed image
        mask (np.array): transformed mask
    """
    if np.random.rand() > 0.5:
        image = np.flip(image, axis=2)
        mask = np.flip(mask, axis=2)

    angle = draw_angle()
    image = rotate_image_tf(image, angle, interpol_method='bilinear').numpy()
    mask = rotate_image_tf(mask, angle, interpol_method='nearest').numpy()

    brightness_factor = np.random.uniform(0.90, 1.00)
    image = np.clip(image * brightness_factor, 0, 1)

    return image, mask


def generate_augmented_data(image_dir, mask_dir, num_augmentations=1):
    """
    Load images and assigned masks to generate augmented data and save them.

    Args:
        image_dir (string): directory of images
        mask_dir (string): directory of masks
        num_augmentations (int): amount of augmented samples
    """
    image_files = sorted([f for f in os.listdir(image_dir) if f.endswith('.npy')])
    mask_files = sorted([f for f in os.listdir(mask_dir) if f.endswith('.npy')])

    img_num = len(image_files)

    for img_file, mask_file in zip(image_files, mask_files):
        img_path = os.path.join(image_dir, img_file)
        mask_path = os.path.join(mask_dir, mask_file)
        image = np.load(img_path)
        mask = np.load(mask_path)

        for i in range(num_augmentations):
            aug_image, aug_mask = augment_image(image.copy(), mask.copy())
            vol_num = img_file.split("_vol_")[0]
            new_vol_num = int(vol_num) + img_num * (i + 1)
            aug_img_file = img_file.replace(vol_num, f"{new_vol_num}")
            aug_mask_file = mask_file.replace(vol_num, f"{new_vol_num}")
            np.save(os.path.join(image_dir, aug_img_file), aug_image)
            np.save(os.path.join(mask_dir, aug_mask_file), aug_mask)


def shuffle_images(image_dir, mask_dir):
    """
    Shuffle images and assigned masks in directory.

    Args:
        image_dir (string): directory of images
        mask_dir (string): directory of masks
    """
    image_files = sorted([f for f in os.listdir(image_dir) if f.endswith('.npy')])
    mask_files = sorted([f for f in os.listdir(mask_dir) if f.endswith('.npy')])

    images = []
    masks = []

    for img_file, mask_file in zip(image_files, mask_files):
        img_path = os.path.join(image_dir, img_file)
        mask_path = os.path.join(mask_dir, mask_file)
        images.append(np.load(img_path))
        masks.append(np.load(mask_path))

    # Shuffle indices of arrays
    samples_num = len(images)
    print('Number of samples:' + str(samples_num))
    volume_indices = list(range(samples_num))
    Random(42).shuffle(volume_indices)

    for i, volume_idx in enumerate(volume_indices):
        vol_image, vol_mask = images[volume_idx], masks[volume_idx]
        np.save(image_dir + "/" + str(i) + "_vol_images.npy", vol_image)
        np.save(mask_dir + "/" + str(i) + "_vol_masks.npy", vol_mask.astype(np.uint8))



### DATA NORMALIZATION ###

def min_max_vol_norm(volume, shifted=True):
    """
    Apply min max normalization within volume.
    Args:
        volume (np.array): volume to normalize
        shifted (boolean): if pixels values should be shifted by minimum value (bring minimum to 'zero')
    Returns:
        normalized_volume (np.array): normalized volume
    """
    normalized_volume = np.zeros_like(volume, dtype=np.float32)

    if shifted:
        for ch in range(volume.shape[-1]):
            for d in range(volume.shape[0]):
                min_val = np.min(volume[d, :, :, ch])
                volume[d, :, :, ch] = volume[d, :, :, ch] + min_val

    for ch in range (volume.shape[-1]):
        vol_min, vol_max = np.min(volume[:, :, :, ch]), np.max(volume[:, :, :, ch])
        normalized_volume[:, :, :, ch] = (volume[:, :, :, ch] - vol_min) / (vol_max - vol_min)

    return normalized_volume


def percentile_min_max_vol_norm(volume, lower_percentile=0, upper_percentile=99, shifted=True):
    """
    Percentile min-max normalization for MRI 4D volume (D, H, W, C).
    Normalize every slice of volume (D dimension) basing on chosen percentile for pixel intensity.

    Args:
        volume (np.array): Numpy array of shape (D, H, W, C).
        lower_percentile (int): Lower percentile (fling background away).
        upper_percentile (int): Upper percentile to determine scale of normalization.
        shifted (boolean): if pixels values should be shifted by minimum value (bring minimum to 'zero')

    Returns:
        normalized_volume (np.array): normalized volume
    """
    normalized_volume = np.zeros_like(volume, dtype=np.float32)

    if shifted:
        for ch in range(volume.shape[-1]):
            for d in range(volume.shape[0]):
                min_val = np.min(volume[d, :, :, ch])
                volume[d, :, :, ch] = volume[d, :, :, ch] - min_val

    for ch in range (volume.shape[-1]):
        p_high = np.percentile(volume[:, :, :, ch], upper_percentile)
        clipped = np.clip(volume[:, :, :, ch], None, p_high)
        min_val = np.min(clipped)
        max_val = np.max(clipped)
        normalized = (clipped - min_val) / (max_val - min_val)
        normalized_volume[:, :, :, ch] = normalized

    return normalized_volume


def percentile_slice_norm(slice, p_low, p_high):
    """
    Apply percentile min max normalization on single slice within volume.

    Args:
        slice (np.array): slice to normalize
        p_low (int): Lower percentile.
        p_high (int): Upper percentile.
    Returns:
        normalized_slice (np.array): normalized slice
    """
    slice_clipped = np.clip(slice, p_low, p_high)
    normalized_slice = (slice_clipped - p_low) / (p_high - p_low)
    return normalized_slice


def min_max_by_slice_norm(volume):
    """
    Apply min max normalization on slices in whole volume.

    Args:
        volume (np.array): volume to normalize
    Returns:
        normalized_volume (np.array): normalized volume
    """
    normalized_volume = np.zeros_like(volume, dtype=np.float32)
    for ch in range(volume.shape[-1]):
        for d in range(volume.shape[0]):
            min_val = np.min(volume[d, :, :, ch])
            max_val = np.max(volume[d, :, :, ch])
            if min_val != max_val:
                normalized_volume[d, :, :, ch] = (volume[d, :, :, ch] - min_val) / (max_val - min_val)

    return normalized_volume


def z_score_vol_norm(volume):
    """
    Apply z-score normalization within volume.
    Args:
        volume (np.array): volume to normalize
    Returns:
        normalized_volume (np.array): normalized volume
    """
    normalized_volume = np.zeros_like(volume, dtype=np.float32)
    for ch in range (volume.shape[-1]):
        mean = np.mean(volume[:, :, :, ch])
        std = np.std(volume[:, :, :, ch])
        if std == 0:
            normalized = (volume[:, :, :, ch] - mean)
        else:
            normalized = (volume[:, :, :, ch] - mean) / std
        normalized_volume[:, :, :, ch] = normalized

    return normalized_volume