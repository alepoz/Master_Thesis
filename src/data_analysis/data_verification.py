import os
from image_loader import ImageLoader
import numpy as np
import const

START_VOL = 1
END_VOL = 185

def find_all_volumes(path=const.DATA_PATH):
    """
    Find all volumes by number.

    Args:
        path (string): directory of volumes data.
    """
    directory = os.fsencode(path)
    volumes_num = []

    for file in os.listdir(directory):
        filename = os.fsdecode(file)
        if filename.endswith(".h5"):
            num = int(filename.split("volume_")[1].split("_slice")[0])
            volumes_num.append(num)

    return set(volumes_num)


def check_background_slices():
    """
    Check amount of 2D images representing only background (black pixels without tissue) in every volume.
    Find maximum number of these images to be cut equally in all volumes.
    """
    li = ImageLoader()
    volumes = li.load_volumes(START_VOL, END_VOL)
    print("Number of volumes: ", len(volumes))

    all_slices_num = []
    for vol in volumes:
        print("Volume number: ", vol.number)
        vol.normalize_slices()
        slices_num = 0
        slices_cut = []
        for idx, slice in enumerate(vol.slices):
            modes = 0
            for i, mode in enumerate(slice.image_data):
                if np.all(mode == 0.00):
                    modes += 1
            if modes == 4:
                slices_num += 1
                slices_cut.append(idx)
        print("Slice idx to cut:", slices_cut)
        print("Last 6 slices included:", all(x > 148 for x in slices_cut[-6:]))
        print("Vol: ", vol.number, " slices to cut: ", slices_num)
        all_slices_num.append(slices_num)

    print(f"Max slices to be cut in every volume: {min(all_slices_num)}\n")


def check_slices_without_tumor():
    """
    Check if any volume doesn't contain any tumor segment (only background).
    """
    li = ImageLoader()
    volumes = li.load_volumes(START_VOL, END_VOL)
    print("Number of volumes: ", len(volumes))
    no_tumor_vols = []
    for idx, vol in enumerate(volumes):
        no_tumor = True
        for slice in vol.slices:
            if ((slice.mask_data[0] > 0).any() | (slice.mask_data[1] > 0).any() | (slice.mask_data[2] > 0).any()).any():
                no_tumor = False
                break
        if no_tumor:
            no_tumor_vols.append(idx)
            print("No tumor found in volume: ", idx)

    print(no_tumor_vols)


def calculate_class_distribution(samples_num, path):
    """
    Calculate amount of pixels belonging to classes from dataset in given path.
    Apply normalization using alpha coefficient.

    Args:
        samples_num (int): amount of samples to use for calculation.
        path (string): directory of input data (masks).
    """
    def calculate_alpha(pixels_num):
        pixels_freq = [x / sum(pixels_num) for x in pixels_num]
        alpha = [1 / x for x in pixels_freq]
        alpha_norm = [x / sum(alpha) for x in alpha]
        return alpha_norm

    nrc_px, ed_px, et_px, bg_px = 0, 0, 0, 0
    i = 0
    for filename in os.listdir(path):
        if i < samples_num:
            file = os.path.join(path, filename)
            masks = np.load(file)
            nrc_px = nrc_px + np.count_nonzero(masks[:, :, 0] == 1)
            ed_px = ed_px + np.count_nonzero(masks[:, :, 1] == 1)
            et_px = et_px + np.count_nonzero(masks[:, :, 2] == 1)
            bg_px = bg_px + np.count_nonzero(masks[:, :, 3] == 1)
        else:
            break
        i = i + 1

    print(f"NRC pixels number: {nrc_px}")
    print(f"ED pixels number: {ed_px}")
    print(f"ET pixels numer: {et_px}")
    print(f"Background pixels number: {bg_px}")

    return calculate_alpha([nrc_px, ed_px, et_px, bg_px])


# Find the same slices in test datasets for 2D and 3D images
def find_same_slices_in_2d_3d_datasets(ds_2d_path, ds_3d_path):
    """
    Find and printout filenames containing the same 2D image (slice) from 2 different datasets: 2D and 3D.
    Applied to find same slices from 2D test dataset and 3D test dataset after data shuffling.

    Args:
        ds_2d_path (string): directory of 2D image data.
        ds_3d_path (string): directory of 3D image data.
    """
    files_3d_list = []
    for file_3d in os.listdir(ds_3d_path):
        filename_3d = os.fsdecode(file_3d)
        files_3d_list.append(os.path.join(ds_3d_path, filename_3d))
    files_3d_list = sorted(files_3d_list)

    files_2d_list = []
    for file_2d in os.listdir(ds_2d_path):
        filename_2d = os.fsdecode(file_2d)
        files_2d_list.append(os.path.join(ds_2d_path, filename_2d))
    files_2d_list = sorted(files_2d_list)

    for file_3d in files_3d_list:
        volume = np.load(file_3d)
        for i in range(volume.shape[0]):
            slice_3d = volume[i, :, :, :]
            if np.all(slice_3d == 0.0):
                continue
            for file_2d in files_2d_list:
                slice_2d = np.load(file_2d)
                if (slice_3d == slice_2d).all():
                    print("Index", i, " in volume file: ", file_3d)
                    print("Slice in file: ", file_2d)
                    print("")
