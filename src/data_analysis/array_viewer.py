import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from matplotlib.widgets import CheckButtons
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
from operator import itemgetter

MODALITIES = ['FLAIR', 'T1-weighted (T1)', 'T1 contrast enhancement', 'T2-weighted (T2)']
TUMOR_AREAS = ['NCR/NET', 'Edema (ED)', 'Enhancing Tumour (ET)']

class ArrayViewer:
    """
    ArrayViewer is used for visualization of numpy arrays.
    Applied on transformed images prepared in .npy format or prediction results

    Args:
        image (array): table of 2D images (slices)
        mask (array): table of 2D masks (slices)
    """
    def __init__(self, image, mask):
        self.curr_idx = image.shape[0]//2
        self.fig = None
        self.slider = None
        self.checkbox = None
        self.axes = []
        self.img_num = image.shape[-1]
        self.image_axes = []
        self.image_arr = image
        self.mask_arr = None
        self.mask_visible = True
        self.merge_masks(mask)

    def __update_images_masks(self, val):
        self.curr_idx = int(val) - 1
        for idx, ax in enumerate(self.axes.flatten()):
            new_channel_image = self.image_arr[self.curr_idx, :, :, idx % self.img_num]
            self.image_axes[idx][0].set_data(new_channel_image)
            self.image_axes[idx][1].set_data(self.mask_arr[self.curr_idx, ...])
        plt.draw()

    def __create_slider(self, position):
        ax_slider = plt.axes(position)
        self.slider = Slider(ax_slider, "", 1, self.image_arr.shape[0], valinit=self.curr_idx, valstep=1)
        ax_slider.add_artist(ax_slider.xaxis)

    def __change_mask_visibility(self, label):
        self.mask_visible = not self.mask_visible
        for img in self.image_axes:
            img[1].set_visible(self.mask_visible)
        plt.draw()

    def merge_masks(self, mask):
        mask_1 = np.where(mask[:, :, :, 0] == 1, 1, mask[:, :, :, 0])
        mask_2 = np.where(mask[:, :, :, 1] == 1, 2, mask[:, :, :, 1])
        mask_3 = np.where(mask[:, :, :, 2] == 1, 3, mask[:, :, :, 2])
        self.mask_arr = mask_1 + mask_2 + mask_3

    def display_slices_masks(self):
        title='Image Channels'
        channel_names = MODALITIES
        nrows = 2
        ncols = 2
        if self.img_num == 2:
            channel_names = itemgetter(0, 2)(MODALITIES)
            nrows = 1

        self.fig, self.axes = plt.subplots(nrows, ncols, figsize=(14, 9))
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
            channel_image = self.image_arr[self.curr_idx, :, :, idx % self.img_num]
            img_mask = [ax.imshow(channel_image, cmap='grey', vmin=0, vmax=1),
                        ax.imshow(self.mask_arr[self.curr_idx, ...], cmap=cmap, alpha=0.50, vmin=0, vmax=3)]
            self.image_axes.append(img_mask)
            ax.set_ymargin(0.7)
            ax.set_xmargin(0.7)
            ax.set_title(channel_names[idx % self.img_num], fontdict={'fontsize': 20})

        self.__create_slider([0.05, 0.03, 0.85, 0.03])

        self.slider.on_changed(self.__update_images_masks)

        self.checkbox = CheckButtons(plt.axes([0.82, 0.18, 0.1, 0.05]), ['Mask visible'], [self.mask_visible])
        self.checkbox.on_clicked(self.__change_mask_visibility)
        plt.show()


def display_slices_from_scope(images, start_idx, num):
    """
    Display slices from input in the given amount in a single row
    Args:
        images (array): table of 2D images (slices)
        start_idx (int): starting index of scope to visualize
        num (int): number of images (slices) to display
    """
    fig, axes = plt.subplots(1, num, figsize=(14, 3))
    for idx, ax in enumerate(axes.flatten()):
        slice = images[start_idx + idx , :, :, 0]
        ax.set_ymargin(0.05)
        ax.set_xmargin(0.05)
        ax.xaxis.set_visible(False)
        ax.yaxis.set_visible(False)
        ax.imshow(slice, cmap='grey', vmin=0, vmax=1)
    plt.show()