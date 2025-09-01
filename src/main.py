import numpy as np
import sys
import matplotlib.pyplot as plt
import tensorflow as tf

# Internal dependencies
import const
import setup
from setup import print_script_config
from image_loader import ImageLoader
from data_analysis.image_viewer import ImageViewer
from data_preparation.preparation import prepare_volume_data_in_individual_npy_files
from data_preparation.preparation import prepare_slice_data_in_individual_npy_files
from model.atten_unet_2d_model import attention_unet_2d_model
from model.atten_unet_3d_model import attention_unet_3d_model
from model.trans_unet_2d_model import trans_unet_2d_model
from model.trans_unet_3d_model import trans_unet_3d_model
from model.swin_unet_2d_model import swin_unet_2d_model
from training import train as train
from training import history as history
from testing import test as test
from training.history import show_training_history

if __name__ == "__main__":
    if len(sys.argv) > 1:
        setup.setup_script()

    print(f"Tensorflow version: {tf.__version__}")
    print_script_config()

    if const.SCRIPT_MODE == const.TRAIN_MODE:
        train.train_model()
    elif const.SCRIPT_MODE == const.TEST_MODE:
        test.test_model()
    elif const.SCRIPT_MODE == const.PREDICT_MODE:
        test.predict()
    else:
        print("Incorrect script mode!")
        sys.exit(1)


    ### VIEW IMAGES ###
    #il = ImageLoader()
    #vols = il.load_volumes(4,5)
    #vol = vols[0]
    #iv = ImageViewer(vol, channel_first=False)
    #iv.display_slices_masks()


    ### PREPARE DATA ###
    #prepare_slice_data_in_individual_npy_files(const.DATASET_2D_PATH)
    #prepare_volume_data_in_individual_npy_files(const.DATASET_3D_PATH)


    ### SHOW MODEL ###
    #model = attention_unet_2d_model((128, 128, 2), 4)
    #model = attention_unet_3d_model((128, 128, 128, 2), 4)
    #model = trans_unet_2d_model((128, 128, 2), 4)
    #model = trans_unet_3d_model((128, 128, 128, 2), 4)
    #model = swin_unet_2d_model((128, 128, 2), 4)
    #model.summary()


    ### VERIFY DATASET LOADER ###
    #dl.verify_dataset()


    ### TRAINING HISTORY ###
    #history.show_training_history()