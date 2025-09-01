import argparse
import sys
from pathlib import Path
import tensorflow as tf

import const


def parse_arguments():
    if len(sys.argv) == 1:
        print("Error: No arguments provided. Use -h or --help for usage information.")
        sys.exit(1)

    parser = argparse.ArgumentParser(
        description="Script for training and testing models",
        usage="python main.py [-h|--help] [--train <'swin_unet', 'trans_unet', 'unet'>] [--test <'swin_unet', 'trans_unet', 'unet'>] [--predict 'model_arch' 'model_filename', 'image_num'] [--dimension <'2d'|'3d'>] [--enable_gpu] [--epochs_num <number>] [--batch_size <number>]"
    )
    parser.add_argument("--train", type=str, choices=const.MODEL_TYPES, help="Train chosen model.")
    parser.add_argument("--test", type=str, choices=const.MODEL_TYPES, help="Test chosen model.")
    parser.add_argument("--predict", nargs=3, type=str, help="Make prediction on given image using chosen model.")
    parser.add_argument("--dimension", type=str, choices=const.DIMENSIONS.keys(), help="Data dimension ('2d' or '3d')")
    parser.add_argument("--enable_gpu", action="store_true", help="Enable training on GPU.")
    parser.add_argument("--epochs_num", type=int, help="Epochs amount (default is 25)")
    parser.add_argument("--batch_size", type=int, help="Batch size (default is 32)")

    args = parser.parse_args()

    if not args.train and not args.test and not args.predict:
        print("Model to train/test/predict needs to be selected!")
        sys.exit(1)

    if sum([bool(args.train), bool(args.test), bool(args.predict)]) >= 2:
        print("Parameters --train, --test and --predict can't be combined together!")
        sys.exit(1)

    if (args.train or args.test or args.predict) and not args.dimension:
        parser.error("--dimension is required when --train or --test or --predict is specified.")

    # required
    script_mode = ""
    model = ""
    dimension = args.dimension
    # optionals (assigned default values)
    gpu_enabled = False
    epochs_num = const.EPOCHS_NUM
    batch_size = const.BATCH_SIZE
    predict_params = const.PREDICT_PARAMS

    if args.train:
        model = args.train
        script_mode = const.TRAIN_MODE
    elif args.test:
        model = args.test
        script_mode = const.TEST_MODE
    elif args.predict:
        script_mode = const.PREDICT_MODE
        if args.predict[0] not in const.MODEL_TYPES:
            parser.error(f"--predict: first argument must be one of {const.MODEL_TYPES}, got '{args.predict[0]}'")
        model = args.predict[0]
        predict_params[const.PREDICT_MODEL_FILENAME] = args.predict[1]
        predict_params[const.PREDICT_IMAGE_NUM] = args.predict[2]

    if args.enable_gpu:
        gpu_enabled = True
    if args.epochs_num and args.epochs_num > 0:
        epochs_num = args.epochs_num
    if args.batch_size and args.batch_size > 0:
        batch_size = args.batch_size

    return script_mode, model, dimension, gpu_enabled, epochs_num, batch_size, predict_params


def setup_script():
    script_mode, selected_model, selected_dimension, gpu_enabled, epochs_num, batch_size, predict_params = parse_arguments()
    const.SCRIPT_MODE = script_mode
    const.SELECTED_MODEL = selected_model
    const.SELECTED_DIMENSIONS = const.DIMENSIONS[selected_dimension]
    change_data_paths()
    const.GPU_ENABLED = gpu_enabled
    const.EPOCHS_NUM = epochs_num
    const.BATCH_SIZE = batch_size
    const.PREDICT_PARAMS = predict_params

    if not const.GPU_ENABLED:
        print("Disabling training on GPU...")
        tf.config.set_visible_devices([], 'GPU')


def change_data_paths():
    if const.SELECTED_DIMENSIONS == const.DIMENSIONS[const.TWO_DIMENSIONAL]:
        const.DATASET_PATH = const.DATASET_2D_PATH
        const.MODEL_PATH = const.MODELS_2D_PATH
    else:
        const.DATASET_PATH = const.DATASET_3D_PATH
        const.MODEL_PATH = const.MODELS_3D_PATH

    const.TEST_MODEL_PATH = f"{const.MODELS_PATH}/{const.SELECTED_MODEL}_{const.SELECTED_DIMENSIONS}d"

    const.TRAIN_IMAGE_DIR = f"{const.DATASET_PATH}/train_data/images/"
    const.TRAIN_MASK_DIR = f"{const.DATASET_PATH}/train_data/masks/"
    const.TEST_IMAGE_DIR = f"{const.DATASET_PATH}/test_data/images/"
    const.TEST_MASK_DIR = f"{const.DATASET_PATH}/test_data/masks/"
    const.VAL_IMAGE_DIR = f"{const.DATASET_PATH}/val_data/images/"
    const.VAL_MASK_DIR = f"{const.DATASET_PATH}/val_data/masks/"


def get_src_path():
    return Path(__file__).resolve().parent


def get_root_path():
    project_root = Path(__file__).resolve().parent
    while not (project_root / ".git").exists():
        if project_root.parent == project_root:
            raise RuntimeError("Project root not found!")
        project_root = project_root.parent
    return project_root


def print_script_config():
    print(f"""
    Script config:

        Script mode: {const.SCRIPT_MODE}
        Model type: {const.SELECTED_MODEL}
        Dimensions: {const.SELECTED_DIMENSIONS}
        GPU enabled: {const.GPU_ENABLED}
        Epochs number: {const.EPOCHS_NUM}
        Batch size: {const.BATCH_SIZE}
        Predict params: {const.PREDICT_PARAMS}
    """)