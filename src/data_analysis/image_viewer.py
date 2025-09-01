import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from matplotlib.widgets import CheckButtons
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
from operator import itemgetter

from data import VolumeData

MODALITIES = ['FLAIR', 'T1-weighted',
              'T1 contrast enhancement', 'T2-weighted']

TUMOR_AREAS = ['NCR/NET', 'Edema (ED)', 'Enhancing Tumour (ET)']

class ImageViewer:
    """
    ImageViewer is used for visualization of VolumeData or SliceData. Applied on images loaded in memory by ImageLoader

    Args:
        args[0] (array): VolumeData object (optional)
        channel_first (bool): indication if array in SliceData represent channel as first dimension
    """
    def __init__(self, *args, channel_first=True):
        if isinstance(args[0], VolumeData):
            self.slices = args[0].slices
            self.channel_first = args[0].channel_first
        else:
            self.slices = []
            self.channel_first = channel_first
        self.curr_idx = 75
        self.fig = None
        self.slider = None
        self.checkbox = None
        self.axes = []
        self.img_num = 0
        self.images = []
        self.merged_masks = []
        self.mask_visible = True

    def __update_images(self, val):
        self.curr_idx = int(val) - 1
        for idx, ax in enumerate(self.axes.flatten()):
            new_channel_image = self.slices[self.curr_idx].image_data[idx % 4, :, :]
            self.images[idx].set_data(new_channel_image)
        plt.draw()

    def __update_masks(self, val):
        self.curr_idx = int(val) - 1
        for idx, ax in enumerate(self.axes.flatten()):
            new_channel_image = self.slices[self.curr_idx].mask_data[idx % 3, :, :]
            self.images[idx].set_data(new_channel_image)
        plt.draw()

    def __update_merged_masks(self, val):
        self.curr_idx = int(val) - 1
        self.images[0].set_data(self.merged_masks[self.curr_idx])
        plt.draw()

    def __update_images_masks(self, val):
        self.curr_idx = int(val) - 1
        for idx, ax in enumerate(self.axes.flatten()):
            if self.channel_first:
                new_channel_image = self.slices[self.curr_idx].image_data[idx % self.img_num, :, :]
            else:
                new_channel_image = self.slices[self.curr_idx].image_data[:, :, idx % self.img_num]
            self.images[idx][0].set_data(new_channel_image)
            self.images[idx][1].set_data(self.merged_masks[self.curr_idx])
        plt.draw()

    def __create_slider(self, position):
        ax_slider = plt.axes(position)
        self.slider = Slider(ax_slider, "", 1, len(self.slices), valinit=self.curr_idx, valstep=1)
        ax_slider.add_artist(ax_slider.xaxis)

    def __change_mask_visibility(self, label):
        self.mask_visible = not self.mask_visible
        for img in self.images:
            img[1].set_visible(self.mask_visible)
        plt.draw()

    def display_slices(self, slices):
        """
        Display only images from given slices
        Args:
            slices (SliceData): slices to display
        """
        self.slices = slices
        title='Image Channels'
        channel_names = MODALITIES
        nrows, ncols = 2, 2
        figsize = (9, 9)
        self.fig, self.axes = plt.subplots(nrows, ncols, figsize=figsize)
        plt.tight_layout()
        plt.suptitle(title, fontsize=15, y=1.0)
        plt.subplots_adjust(top=0.9, bottom=0.1, left=0.1, right=0.9)
        plt.subplots_adjust(wspace=0.2, hspace=0.3)

        for idx, ax in enumerate(self.axes.flatten()):
            channel_image = self.slices[self.curr_idx].image_data[idx % 4, :, :]
            self.images.append(ax.imshow(channel_image, cmap='grey'))
            ax.set_ymargin(0.5)
            ax.set_xmargin(0.5)
            ax.axis('off')
            ax.set_title(channel_names[idx % 4])

        self.__create_slider([0.05, 0.03, 0.85, 0.03])
        self.slider.on_changed(self.__update_images)

        plt.show()

    def display_masks(self, slices):
        """
        Display only masks from given slices
        Args:
            slices (SliceData): slices to display
        """
        self.slices = slices
        title = 'Mask Channels'
        channel_names = TUMOR_AREAS
        self.fig, self.axes = plt.subplots(1, 3, figsize=(12, 5))
        plt.tight_layout()
        plt.suptitle(title, fontsize=15, y=1.0)
        plt.subplots_adjust(top=0.9, bottom=0.1, left=0.1, right=0.9)
        plt.subplots_adjust(wspace=0.2, hspace=0.3)

        for idx, ax in enumerate(self.axes.flatten()):
            channel_image = self.slices[self.curr_idx].mask_data[idx % 3, :, :]
            self.images.append(ax.imshow(channel_image, cmap='grey'))
            ax.set_ymargin(0.5)
            ax.set_xmargin(0.5)
            ax.axis('off')
            ax.set_title(channel_names[idx % 3])

        self.__create_slider([0.05, 0.06, 0.85, 0.03])
        self.slider.on_changed(self.__update_masks)

        plt.show()

    def __merge_masks(self, slices):
        for slice in slices:
            if slice.mask_data.shape[-1] == 3:
                mask_bkg = np.zeros(slice.mask_data.shape[0:2], dtype=float)
                mask_1 = np.where(slice.mask_data[:, :, 0] == 1, 1, slice.mask_data[:, :, 0])
                mask_2 = np.where(slice.mask_data[:, :, 1] == 1, 2, slice.mask_data[:, :, 1])
                mask_3 = np.where(slice.mask_data[:, :, 2] == 1, 3, slice.mask_data[:, :, 2])
                self.merged_masks.append(mask_bkg + mask_1 + mask_2 + mask_3)
            else:
                mask_1 = np.where(slice.mask_data[0, :, :] == 1, 0, slice.mask_data[0, :, :])
                mask_2 = np.where(slice.mask_data[1, :, :] == 1, 1, slice.mask_data[1, :, :])
                mask_3 = np.where(slice.mask_data[2, :, :] == 1, 2, slice.mask_data[2, :, :])
                mask_4 = np.where(slice.mask_data[3, :, :] == 1, 3, slice.mask_data[3, :, :])
                self.merged_masks.append(mask_1 + mask_2 + mask_3 + mask_4)

    def display_merged_masks(self, slices):
        """
        Display only masks from given slices, masks are reshaped to 1 channel (segments have values <0,3>)
        Args:
            slices (SliceData): slices to display
        """
        self.__merge_masks(slices)
        title = 'Merged masks'
        self.fig, self.axes = plt.subplots(1, 1, figsize=(4, 5))
        plt.tight_layout()
        plt.suptitle(title, fontsize=15, y=1.0)
        plt.subplots_adjust(top=0.9, bottom=0.1, left=0.1, right=0.9)
        plt.subplots_adjust(wspace=0.2, hspace=0.3)

        self.images.append(self.axes.imshow(self.merged_masks[self.curr_idx], cmap='grey'))
        self.axes.set_ymargin(0.5)
        self.axes.set_xmargin(0.5)
        self.axes.axis('off')

        self.__create_slider([0.05, 0.06, 0.85, 0.03])
        self.slider.on_changed(self.__update_merged_masks)

        plt.show()

    def display_slices_masks(self, slices):
        """
        Display both images and masks from given slices
        Args:
            slices (SliceData): slices to display
        """
        self.slices = slices
        self.img_num = self.slices[0].image_data.shape[-1]
        self.__merge_masks(slices)
        title='Image Channels'
        channel_names = MODALITIES
        nrows = 1
        ncols = 4
        figsize = (14, 9)
        if self.img_num == 2:
            channel_names = itemgetter(0, 2)(MODALITIES)
            nrows = 1

        self.fig, self.axes = plt.subplots(nrows, ncols, figsize=figsize)
        plt.suptitle(title, fontsize=15, y=1.0)
        plt.subplots_adjust(top=0.9, bottom=0.1, left=0.05, right=0.80, wspace=0.05, hspace=0.3)

        cmap = ListedColormap([(1, 1, 1, 0), 'red', 'blue', 'purple'])
        tumor_legend = [
            Patch(facecolor='red', edgecolor='black', label=TUMOR_AREAS[0]),
            Patch(facecolor='blue', edgecolor='black', label=TUMOR_AREAS[1]),
            Patch(facecolor='purple', edgecolor='black', label=TUMOR_AREAS[2])
        ]
        self.fig.legend(handles=tumor_legend, loc='upper right')

        for idx, ax in enumerate(self.axes.flatten()):
            if self.channel_first:
                channel_image = self.slices[self.curr_idx].image_data[idx % self.img_num, :, :]
            else:
                channel_image = self.slices[self.curr_idx].image_data[:, :, idx % self.img_num]
            img_mask = [ax.imshow(channel_image, cmap='grey', vmin=0, vmax=1),
                        ax.imshow(self.merged_masks[self.curr_idx], cmap=cmap, alpha=0.50, vmin=0, vmax=3)]
            self.images.append(img_mask)
            ax.set_ymargin(0.5)
            ax.set_xmargin(0.5)
            ax.set_title(channel_names[idx % self.img_num], fontdict={'fontsize': 15})
            ax.xaxis.set_visible(False)
            ax.yaxis.set_visible(False)

        self.__create_slider([0.05, 0.03, 0.85, 0.03])

        self.slider.on_changed(self.__update_images_masks)

        self.checkbox = CheckButtons(plt.axes([0.82, 0.18, 0.1, 0.05]), ['Mask visible'], [self.mask_visible])
        self.checkbox.on_clicked(self.__change_mask_visibility)
        plt.show()
