import json
import os
import h5py
import tracemalloc
from itertools import chain
from concurrent.futures import ProcessPoolExecutor

from data import *
import data_preparation.transformation as transform
import const as const


class ImageLoader:
    def __init__(self):
        self.volume_num = None,
        self.slices_num = None,
        self.img_props = {
            'transposed': True,
            'cropped': True,
            'interpolated': True,
            'height_cut': [30, 210],
            'width_cut': [30, 210]
        }

    def __find_slices(self, volume, slice=None, path=const.DATA_PATH):
        """
        Find file paths containing slices of given volume.
        """
        directory = os.fsencode(path)
        if not slice:
            prefix = "volume_" + str(volume) + "_"
        else:
            prefix = "volume_" + str(volume) + "_slice_" + str(slice) + "."
        dir_list=[]

        for file in os.listdir(directory):
            filename = os.fsdecode(file)

            if filename.startswith(prefix) and filename.endswith(".h5"):
                dir_list.append(os.path.join(path, filename))
        return dir_list

    def __load_volume_slices(self, vol_num, dir_list):
        """
        Load slices of single volume wirth 'vol_num' and transform each slice (image and mask) separately.
        """
        slices = []
        dir_list = sorted(dir_list, key=lambda file_name: int(file_name.split("_slice_")[1].split(".")[0]))
        for file in dir_list:
            with h5py.File(file, "r") as f:
                slice_num = file.split("_slice_")[1].split(".")[0]
                if self.img_props['cropped']:
                    start_h, end_h = self.img_props['height_cut']
                    start_w, end_w = self.img_props['width_cut']
                    #image_data = f['image'][start_w:end_w, start_h:end_h, :]  # all
                    #image_data = f['image'][start_w:end_w, start_h:end_h, 2:3] # t1ce
                    image_data = f['image'][start_w:end_w, start_h:end_h, [0,2]] # flair and t1ce
                    mask_data = f['mask'][start_w:end_w, start_h:end_h, :]
                else:
                    #image_data = f['image'][:, :, :] # all
                    #image_data = f['image'][:, :, 2:3] # t1ce
                    image_data = f['image'][:, :, [0,2]] # flair and t1ce
                    mask_data = f['mask'][:]

            # Image normalization
            transform.normalize_image(image_data)

            # Image and mask interpolation
            if self.img_props['interpolated']:
                # On-hot encoding with interpolation
                image_data, mask_data = transform.interpolate(image_data, mask_data)
            else:
                # One-hot encoding without interpolation
                mask_data = transform.one_hot_encode(mask_data)

            # Image and mask transposition
            if self.img_props['transposed']:
                image_data, mask_data = transform.transpose(image_data, mask_data)

            slices.append(SliceData(slice_num, image_data, mask_data))

        volume = VolumeData(vol_num, slices, self.img_props['transposed'])
        return volume

    def load_volumes(self, start_vol, end_vol):
        """
        Load slices of volumes from scope <start_vol, end_vol> and transform each slice (image and mask).
        """
        volumes = []
        for i in range(start_vol, end_vol):
            slices_dir = self.__find_slices(i)
            vol = self.__load_volume_slices(i, slices_dir)
            vol.remove_background_images()
            vol.set_slice_num(128) #adjust number of slices in volume
            volumes.append(vol)
        return volumes

    def load_volume_from_conf(self):
        with open(const.CONF_PATH + 'conf.json', 'r') as file:
            config = json.load(file)

        self.volume_num = config["loadData"]["volume"]
        self.slices_num = config["loadData"]["slice"]
        print("Volume:", self.volume_num)
        print("Slice:", self.slices_num)
        print("Image view:", config["viewData"]["image"])
        print("Mask view:", config["viewData"]["mask"])
        print("Mode:", config["viewData"]["mode"])

        slices_dir = []
        if isinstance(self.slices_num, int):
            slices_dir = self.__find_slices(self.volume_num, self.slices_num)
        elif self.slices_num == "all":
            slices_dir = self.__find_slices(self.volume_num)

        return self.__load_volume_slices(self.volume_num, slices_dir)


### Functions used for multiple ImageLoader processes

def load_volumes_process(r):
    """
    Run process to load data.
    Args:
        r (List): Process arguments as a list of 2 values: start volume number and end volume number.
    """

    start_idx, end_idx = r
    li = ImageLoader()

    if const.TRACE:
        tracemalloc.start()
        #volumes = li.load_volumes_slices(start_idx, end_idx)
        volumes = li.load_volumes(start_idx, end_idx)
        snapshot = tracemalloc.take_snapshot()
        topstats = snapshot.statistics('lineno')
        memoryinfo = [(stat.traceback, stat.size) for stat in topstats[:5]]
        print(topstats)
        print(memoryinfo)
        print("")
        return volumes
    else:
        return li.load_volumes(start_idx, end_idx)


def load_volumes_multiprocessing(volumes_n, process_n):
    """
    Run multiple processes to load data in parallel.
    Args:
        volumes_n (int): Number of volumes to load.
        process_n (int): Number of parallel processes to create.
    """

    def split_to_sections(number=100, sections=5):
        """
        Function to split given number to given amount of sections.
        Used to split data loaded by multiple processes.
        """
        step = number // sections
        ranges = [(i * step + 1, (i + 1) * step + 1) for i in range(sections)]
        ranges[-1] = (ranges[-1][0], number + 1)
        return ranges

    ranges = split_to_sections(volumes_n, process_n)
    with ProcessPoolExecutor() as executor:
        volumes = list(executor.map(load_volumes_process, ranges))

    volumes = list(chain.from_iterable(volumes))
    return volumes


# Loading volumes (images and masks) as array

def load_volume_as_array(volume_num, path):
    """
    Load all slices of given number crop them and concatenate into 4D images and masks.
    Function used mainly for visualization purpose so no transformations are needed
    """
    directory = os.fsencode(path)
    prefix = "volume_" + str(volume_num) + "_"
    dir_list = []
    for file in os.listdir(directory):
        filename = os.fsdecode(file)

        if filename.startswith(prefix) and filename.endswith(".h5"):
            dir_list.append(os.path.join(path, filename))

    start=30
    end=210
    slices_img = []
    slices_mask = []
    dir_list = sorted(dir_list, key=lambda file_name: int(file_name.split("_slice_")[1].split(".")[0]))
    for file in dir_list:
        with h5py.File(file, "r") as f:
            #image_data = f['image'][:, :, [0,2]]
            #mask_data = f['mask'][:, :, :]
            image_data = f['image'][start:end, start:end, [0,2]]
            mask_data = f['mask'][start:end, start:end, :]

        slices_img.append(image_data)
        slices_mask.append(mask_data)

    return np.asarray(slices_img), np.asarray(slices_mask)
