from setup import get_root_path

# Script modes
TRAIN_MODE = "train"
TEST_MODE = "test"
PREDICT_MODE = "predict"

# Models
SWIN_UNET = "swin_unet"
TRANS_UNET = "trans_unet"
UNET = "unet"
MODEL_TYPES = [SWIN_UNET, TRANS_UNET, UNET]

# Dimensions
TWO_DIMENSIONAL = "2d"
THREE_DIMENSIONAL = "3d"
DIMENSIONS = {
    TWO_DIMENSIONAL: 2,
    THREE_DIMENSIONAL: 3
}

PREDICT_MODEL_FILENAME = ""
PREDICT_IMAGE_NUM = ""
PREDICT_PARAMS = {
   PREDICT_MODEL_FILENAME: "",
   PREDICT_IMAGE_NUM: ""
}

# Script config values
SCRIPT_MODE = TRAIN_MODE
SELECTED_MODEL = UNET
SELECTED_DIMENSIONS = DIMENSIONS[TWO_DIMENSIONAL]
GPU_ENABLED = False
EPOCHS_NUM = 25
BATCH_SIZE = 32

TRACE = False
DEBUG = False
VOL_NUM = 369

MODES = "flair_1tce"
VOLS_NUM = "100"

# Paths

DATA_PATH = "/Users/ola/Documents/ML/archive/BraTS2020_training_data/content/data/"

TENSOR_PATH = f"{get_root_path()}/data/tensor_data"
MODELS_PATH = f"{get_root_path()}/data/trained_models"
PREDICTIONS_PATH = f"{get_root_path()}/data/predicted"
DATASET_2D_PATH = f"{TENSOR_PATH}/369_vols_2d_flair_1tce"
DATASET_3D_PATH = f"{TENSOR_PATH}/369_vols_3d_flair_1tce"

## Final paths
DATASET_PATH = DATASET_2D_PATH if SELECTED_DIMENSIONS == DIMENSIONS[TWO_DIMENSIONAL] else DATASET_3D_PATH
MODEL_PATH = f"{MODELS_PATH}/{SELECTED_MODEL}_{SELECTED_DIMENSIONS}d"
TEST_MODEL_PATH = f"{MODELS_PATH}/{SELECTED_MODEL}_{SELECTED_DIMENSIONS}d"

TRAIN_IMAGE_DIR = f"{DATASET_PATH}/train_data/images/"
TRAIN_MASK_DIR = f"{DATASET_PATH}/train_data/masks/"
TEST_IMAGE_DIR = f"{DATASET_PATH}/test_data/images/"
TEST_MASK_DIR = f"{DATASET_PATH}/test_data/masks/"
VAL_IMAGE_DIR = f"{DATASET_PATH}/val_data/images/"
VAL_MASK_DIR = f"{DATASET_PATH}/val_data/masks/"

CONF_PATH = f"{get_root_path()}/src/"