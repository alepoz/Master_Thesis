import numpy as np
import math
import logging
logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)


class SliceData:
    """
    Represent single slice data which consist of image and mask.

    Args:
        slice_num (int): Slice's number in volume.
        img (np.array): Slice's original MRI image.
        mask (np.array): Slice's mask after segmentation.
    """

    def __init__(self, slice_num, img, mask):
        self.number = slice_num
        self.image_data = img
        self.mask_data = mask

    def get_img(self):
        return self.image_data

    def get_mask(self):
        return self.mask_data


class VolumeData:
    """
    Represent single volume data consist of slices set.

    Args:
        vol_num (int): Volume's number.
        slices (List): All slices in volume while single slice is represented as SliceData.
        channel_first (bool): Whether slices are represent in "channels-first" format (channels, height, width).
            Default: True.
     """

    def __init__(self, vol_num, slices, channel_first=True):
        self.number = vol_num
        self.slices = slices
        self.channel_first = channel_first

    def get_slice(self, idx):
        return self.slices[idx]

    def get_slices(self):
        return self.slices

    def normalize_slices(self):
        """
        Normalize slices in volume one by one using min-max method.
        """

        if self.channel_first:
            print("Normalize: Channel first")
            for slice in self.slices:
                for idx in range(slice.image_data.shape[0]):
                    slice_min = np.min(slice.image_data[idx])
                    slice_max = np.max(slice.image_data[idx])
                    if slice_max > slice_min:
                        slice.image_data[idx] = (slice.image_data[idx] - slice_min) / (slice_max - slice_min)
                    else:
                        slice.image_data[idx].fill(0.0)
        else:
            print("Normalize: Channel last")
            for slice in self.slices:
                for idx in range(slice.image_data.shape[-1]):
                    slice_min = np.min(slice.image_data[:, :, idx])
                    slice_max = np.max(slice.image_data[:, :, idx])
                    if slice_max > slice_min:
                        slice.image_data[:, :, idx] = (slice.image_data[:, :, idx] - slice_min) / (slice_max - slice_min)
                    else:
                        slice.image_data[:, :, idx].fill(0.0)


    def normalize_slices_over_volume(self):
        """
        Normalize slices in volume using min-max method on whole volume.
        """
        modes_num = self.slices[0].image_data[0].shape[0]
        for idx in range(modes_num):
            slices_mode = [slice.image_data[idx] for slice in self.slices]
            global_min = np.min(slices_mode)
            global_max = np.max(slices_mode)
            for slice in slices_mode:
                slice.image_data[idx] = (slice.image_data[idx] - global_min) / (global_max - global_min)


    def keep_t1ce_flair(self):
        """
        Delete not needed modes. Leave only T1-ce and FLAIR modes.
        """
        if self.channel_first:
            for slice in self.slices:
                slice.image_data = np.delete(slice.image_data, [1, 3], axis=0)
        else:
            for slice in self.slices:
                slice.image_data = np.delete(slice.image_data, [1, 3], axis=2)


    def remove_background_images(self):
        """
        Remove slices which represent background (no brain tissue).
        """
        if self.channel_first:
            self.slices = [slice for idx, slice in enumerate(self.slices) if
                           not np.all(slice.image_data == 0, axis=(1, 2)).any()]
        else:
            self.slices = [slice for idx, slice in enumerate(self.slices) if
                           not np.all(slice.image_data == 0, axis=(0,1)).any()]


    def set_slice_num(self, slices_n=128):
        """
        Adjust number of slices to a certain amount:
        - by removing slices without tumor segments,
        - by padding with background slices to reach the desired number.

        Args:
            slices_n (int): Target number of slices.
        """

        slices_len = len(self.slices)
        num_to_cut = slices_len - slices_n
        if num_to_cut < 0:
            # Add slices with arrays filled with zeros to obtain slices amount equal to slices_n
            added_num = slices_n - slices_len
            append_num = math.ceil(added_num / 2)
            for i in range(append_num):
                image_data = np.zeros(self.slices[0].image_data.shape, dtype=np.float32)
                mask_data = np.zeros(self.slices[0].mask_data.shape, dtype=np.float32)
                self.slices.append(SliceData(0, image_data, mask_data))
            for i in range(added_num - append_num):
                image_data = np.zeros(self.slices[0].image_data.shape, dtype=np.float32)
                mask_data = np.zeros(self.slices[0].mask_data.shape, dtype=np.float32)
                self.slices.insert(0, SliceData(0, image_data, mask_data))
            logger.debug(f"{added_num} slices were added to volume {self.number}")
            slices_len = len(self.slices)

        # Check section of slices with tumor
        t_start = None
        t_end = None
        for idx, slice in enumerate(self.slices):
            if np.any(slice.mask_data > 0):
                if t_start is None:
                    t_start = idx
                t_end = idx
        logger.debug(f"Volume {self.number} has {t_start} - {t_end} slices with tumor")
        logger.debug("Slices length: ", slices_len)

        if num_to_cut > 0:
            # Cut slices to get slices_n
            logger.debug(f"Number of slices to cut: {num_to_cut}")
            half = math.ceil(num_to_cut/2)
            margin_start = half
            margin_end = num_to_cut - half

            if margin_start > t_start:
                cut_start = 0
                cut_end = slices_len - margin_end - margin_start
            elif t_end >= (slices_len - margin_end):
                cut_end = slices_len
                cut_start = margin_start + margin_end
            else:
                cut_start = margin_start
                cut_end = slices_len - margin_end

            logger.debug(f"Left slices: {cut_start} - {cut_end - 1}")
            cut_slices_len = len(self.slices[cut_start: cut_end])
            logger.debug(f"Length of cut slices: {cut_slices_len}\n")
            self.slices = self.slices[cut_start: cut_end]

            if  cut_slices_len != 128:
                logger.warning(f"Wrong slices length: {cut_slices_len} in volume {self.number}")
            if  cut_start > t_start or cut_end <= t_end:
                logger.warning(f"Wrong slices cut in volume {self.number}")
        else:
            logger.debug(f"No need to cut slices in volume {self.number}")
