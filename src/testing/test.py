import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
import tensorflow as tf
import os
from tensorflow.keras.models import load_model
from matplotlib.colors import ListedColormap

# Internal dependencies
from training import data_loader as dl
from training import metrics_func as metric
from training import loss_func as loss
from model.embedding import PatchEmbeddingAndPositionEncoding2D
from model.embedding import PatchEmbeddingAndPositionEncoding3D
from model.swin_unet_2d_model import SwinTransformerBlock, PatchMerging, PatchExpanding
from model.swin_unet_3d_model import SwinTransformer3DBlock
import const as const


def build_custom_objects(matrix=False):
    """
    Build dictionary of custom objects included in model. Used for loading model.
    Selected model and dimension is set up in constants.

    Args:
        matrix (bool): If True, then expand custom objects with additional metrics
            used to generate matrix of Dice coefficient. Default: False.
    Returns:
        custom_objects (dict): Dictionary of custom objects' names and their pointer to executing function/class
    """

    if matrix:
        custom_objects = {
            'true_nrc_pred_nrc': metric.dice_coeff_nrc,
            'true_nrc_pred_ed': metric.dice_true_nrc_pred_ed,
            'true_nrc_pred_et': metric.dice_true_nrc_pred_et,
            'true_nrc_pred_bg': metric.dice_true_nrc_pred_bg,
            'true_ed_pred_nrc': metric.dice_true_ed_pred_nrc,
            'true_ed_pred_ed': metric.dice_coeff_ed,
            'true_ed_pred_et': metric.dice_true_ed_pred_et,
            'true_ed_pred_bg': metric.dice_true_ed_pred_bg,
            'true_et_pred_nrc': metric.dice_true_et_pred_nrc,
            'true_et_pred_ed': metric.dice_true_et_pred_ed,
            'true_et_pred_et': metric.dice_coeff_et,
            'true_et_pred_bg': metric.dice_true_et_pred_bg,
            'true_bg_pred_nrc': metric.dice_true_bg_pred_nrc,
            'true_bg_pred_ed': metric.dice_true_bg_pred_ed,
            'true_bg_pred_et': metric.dice_true_bg_pred_et,
            'true_bg_pred_bg': metric.dice_coeff_bg
        }
    else:
        custom_objects = {
            'combined_cce_dice_loss': loss.calculate_combined_cce_dice_loss,
            'dice_coeff_mean': metric.dice_coeff_mean,
            'dice_coeff_nrc': metric.dice_coeff_nrc,
            'dice_coeff_ed': metric.dice_coeff_ed,
            'dice_coeff_et': metric.dice_coeff_et,
            'dice_coeff_bg': metric.dice_coeff_bg,
            'iou_mean': metric.iou_mean
        }

    selected_model = const.SELECTED_MODEL
    selected_dimension = const.SELECTED_DIMENSIONS
    print("Selected model: ", selected_model)

    if selected_model == const.TRANS_UNET:
        trans_unet_objects = {}
        if selected_dimension == const.DIMENSIONS[const.TWO_DIMENSIONAL]:
            trans_unet_objects['SwinTransformerBlock'] = SwinTransformerBlock
            trans_unet_objects['PatchEmbeddingAndPositionEncoding2D'] = PatchEmbeddingAndPositionEncoding2D
        elif selected_dimension == const.DIMENSIONS[const.THREE_DIMENSIONAL]:
            trans_unet_objects['SwinTransformer3DBlock'] = SwinTransformer3DBlock
            trans_unet_objects['PatchEmbeddingAndPositionEncoding3D'] = PatchEmbeddingAndPositionEncoding3D
        custom_objects.update(trans_unet_objects)

    if selected_model == const.SWIN_UNET:
        swin_unet_objects = {
            'SwinTransformerBlock': SwinTransformerBlock,
            'PatchMerging': PatchMerging,
            'PatchExpanding': PatchExpanding
        }
        if selected_dimension == const.DIMENSIONS[const.TWO_DIMENSIONAL]:
            swin_unet_objects['PatchEmbeddingAndPositionEncoding2D'] = PatchEmbeddingAndPositionEncoding2D
        elif selected_dimension == const.DIMENSIONS[const.THREE_DIMENSIONAL]:
            swin_unet_objects['PatchEmbeddingAndPositionEncoding3D'] = PatchEmbeddingAndPositionEncoding3D
        custom_objects.update(swin_unet_objects)

    print("Custom objects: ",custom_objects)

    return custom_objects


def get_custom_objects(selected_model, selected_dimension=None):
    """
    Build dictionary of custom objects included in model. Used for loading model.
    Selected model and dimension is parameterized.

    Args:
        selected_model (string): Selected model, possible values are: "unet", "trans_unet", "swin_unet".
        selected_dimension (string): Selected dimension, possible values are: "2d", "3d" or None. Default: None
    Returns:
        custom_objects (dict): Dictionary of custom objects' names and their pointer to executing function/class.
    """
    custom_objects = {
        'combined_cce_dice_loss': loss.calculate_combined_cce_dice_loss,
        'dice_coeff_mean': metric.dice_coeff_mean,
        'dice_coeff_nrc': metric.dice_coeff_nrc,
        'dice_coeff_ed': metric.dice_coeff_ed,
        'dice_coeff_et': metric.dice_coeff_et,
        'dice_coeff_bg': metric.dice_coeff_bg,
        'iou_mean': metric.iou_mean
    }

    print("Selected model: ", selected_model, " ", selected_dimension)

    if selected_model == "unet":
        return custom_objects
    elif selected_model == "trans_unet":
        trans_unet_objects = {}
        if selected_dimension == "2d":
            trans_unet_objects['SwinTransformerBlock'] = SwinTransformerBlock
            trans_unet_objects['PatchEmbeddingAndPositionEncoding2D'] = PatchEmbeddingAndPositionEncoding2D
        elif selected_dimension == "3d":
            trans_unet_objects['SwinTransformer3DBlock'] = SwinTransformer3DBlock
            trans_unet_objects['PatchEmbeddingAndPositionEncoding3D'] = PatchEmbeddingAndPositionEncoding3D
        else:
            print("Wrong dimension")
            return
        custom_objects.update(trans_unet_objects)

    elif selected_model == "swin_unet":
        swin_unet_objects = {
            'SwinTransformerBlock': SwinTransformerBlock,
            'PatchMerging': PatchMerging,
            'PatchExpanding': PatchExpanding
        }
        if selected_dimension == "2d":
            swin_unet_objects['PatchEmbeddingAndPositionEncoding2D'] = PatchEmbeddingAndPositionEncoding2D
        elif selected_dimension == "3d":
            swin_unet_objects['PatchEmbeddingAndPositionEncoding3D'] = PatchEmbeddingAndPositionEncoding3D
        else:
            print("Wrong dimension")
            return
        custom_objects.update(swin_unet_objects)
    else:
        print("Wrong model's name")
        return

    return custom_objects


def test_model(file):
    """
    Test chosen model on test dataset. Function prints out resulted metrics.
    Args:
        file (string): H5 file containing model.
    """

    model_5h_file = const.TEST_MODEL_PATH + f"/{file}"
    #model_5h_file = file

    # ===== 1. PREPARE CUSTOM OBJECTS =====
    custom_objects = build_custom_objects()

    # ===== 2. LOAD MODEL =====
    model = load_model(model_5h_file, custom_objects=custom_objects)
    model.summary()

    # ===== 3. TEST MODEL =====
    test_dataset = dl.get_dataset(const.TEST_IMAGE_DIR, const.TEST_MASK_DIR, const.BATCH_SIZE, data_dim=const.SELECTED_DIMENSIONS)
    test_samples_num = dl.get_num_of_test_samples()
    steps = test_samples_num // const.BATCH_SIZE

    test_loss, test_dice_mean, test_dice_nrc, test_dice_ed, test_dice_et, test_dice_bg, test_iou_mean = model.evaluate(test_dataset, steps=steps)

    print(f"Test Loss: {test_loss}")
    print(f"Test Dice Coefficient mean: {test_dice_mean}")
    print(f"Test Dice Coefficient NRC: {test_dice_nrc}")
    print(f"Test Dice Coefficient Edema: {test_dice_ed}")
    print(f"Test Dice Coefficient ET: {test_dice_et}")
    print(f"Test Dice Coefficient background: {test_dice_bg}")
    print(f"Test IoU mean: {test_iou_mean}")


def show_2d_images(test_image, test_mask, pred_mask):
    """
    Visualize 2D data: 2D image, its mask and predicted mask.
    Args:
        test_image (np.array): Tested 2D image.
        test_mask (np.array): True mask assigned to tested image.
        pred_mask (np.array): Predicted mask.
    """

    plt.figure(figsize=(12,12))

    if test_image.shape[-1] == 1:
        plt.subplot(331)
        plt.imshow(test_image[:, :, 0], cmap='gray')
        plt.title('Image t1ce')
    if test_image.shape[-1] == 2:
        plt.subplot(331)
        plt.imshow(test_image[:, :, 0], cmap='gray')
        plt.title('Image flair')
        plt.subplot(332)
        plt.imshow(test_image[:, :, 1], cmap='gray')
        plt.title('Image t1ce')
    plt.subplot(334)
    plt.imshow(test_mask[:, :, 0])
    plt.title('NCR/NET')
    plt.subplot(335)
    plt.imshow(test_mask[:, :, 1])
    plt.title('Edema (ED)')
    plt.subplot(336)
    plt.imshow(test_mask[:, :, 2])
    plt.title('Enhancing Tumour (ET)')
    plt.subplot(337)
    plt.imshow(pred_mask[:, :, 0])
    plt.title('Predict: NCR/NET')
    plt.subplot(338)
    plt.imshow(pred_mask[:, :, 1])
    plt.title('Predict: Edema (ED)')
    plt.subplot(339)
    plt.imshow(pred_mask[:, :, 2])
    plt.title('Predicts')
    plt.show()


def show_3d_images(test_image, test_mask, pred_mask, idx):
    """
    Visualize 2D data of volume: 3D image, its mask and predicted mask.
    Args:
        test_image (np.array): Tested 3D image.
        test_mask (np.array): True mask assigned to tested image.
        pred_mask (np.array): Predicted mask.
        idx (int): Index of slice in volume (image) to visualize.
    """

    plt.figure(figsize=(12,12))

    if test_image.shape[-1] == 1:
        plt.subplot(331)
        plt.imshow(test_image[idx, :, :, 0], cmap='gray')
        plt.title('Image t1ce')
    if test_image.shape[-1] == 2:
        plt.subplot(331)
        plt.imshow(test_image[idx, :, :, 0], cmap='gray')
        plt.title('Image flair')
        plt.subplot(332)
        plt.imshow(test_image[idx, :, :, 1], cmap='gray')
        plt.title('Image t1ce')
    plt.subplot(334)
    plt.imshow(test_mask[idx, :, :, 0])
    plt.title('NCR/NET')
    plt.subplot(335)
    plt.imshow(test_mask[idx, :, :, 1])
    plt.title('Edema (ED)')
    plt.subplot(336)
    plt.imshow(test_mask[idx, :, :, 2])
    plt.title('Enhancing Tumour (ET)')
    plt.subplot(337)
    plt.imshow(pred_mask[idx, :, :, 0])
    plt.title('Predict: NCR/NET')
    plt.subplot(338)
    plt.imshow(pred_mask[idx, :, :, 1])
    plt.title('Predict: Edema (ED)')
    plt.subplot(339)
    plt.imshow(pred_mask[idx, :, :, 2])
    plt.title('Predicts')
    plt.show()


def predict():
    """
    Predict mask and show up result to compare with ground truth.
    Model and input image are set up at the start of the program as given arguments.
    """

    model_filename = const.PREDICT_PARAMS[const.PREDICT_MODEL_FILENAME]
    img_num = const.PREDICT_PARAMS[const.PREDICT_IMAGE_NUM]

    model_5h_file = const.TEST_MODEL_PATH + "/" + model_filename + ".h5"
    image_path = const.TEST_IMAGE_DIR + img_num + "_vol_images.npy"
    mask_path = const.TEST_MASK_DIR + img_num + "_vol_masks.npy"
    test_image = np.load(image_path)
    test_mask = np.load(mask_path)

    custom_objects = build_custom_objects()

    model = load_model(model_5h_file, custom_objects=custom_objects)
    test_image = np.expand_dims(test_image, axis=0)

    predictions = model.predict(test_image)
    pred_labels = tf.argmax(predictions, axis=-1)
    pred_mask = tf.one_hot(pred_labels, depth=predictions.shape[-1], dtype=tf.float32)

    test_image = np.squeeze(test_image, axis=0)
    pred_mask = np.squeeze(pred_mask, axis=0)

    if test_image.ndim == 4:
        show_3d_images(test_image, test_mask, pred_mask, 90)
    if test_image.ndim == 3:
        show_2d_images(test_image, test_mask, pred_mask)


def predict_by_model(model, dimension, model_file, test_image):
    """
    Predict mask using model and image from given arguments.
    Args:
        model (string): Model's name.
        dimension (string): Data dimension, possible values: "2d", "3d".
        model_file (string): Path to model H5 file.
        test_image (np.array): Image to predict.
    """

    custom_objects = get_custom_objects(model, dimension)
    if not custom_objects:
        return
    test_image = np.expand_dims(test_image, axis=0)
    print("Shape of test image: ", test_image.shape)
    with tf.name_scope(f"{model}_{dimension}"):
        model = load_model(model_file, custom_objects=custom_objects)
        model.summary()
        predictions = model.predict(test_image)

    pred_labels = tf.argmax(predictions, axis=-1)
    pred_mask = tf.one_hot(pred_labels, depth=predictions.shape[-1], dtype=tf.float32)

    pred_mask = np.squeeze(pred_mask, axis=0)
    tf.compat.v1.reset_default_graph()
    return pred_mask


def compare_predictions(img_num, vol_num, slice_idx, model, dim):
    """
    Perform prediction on the same image as single slice using 2D model and as a part of volume using 3D model.
    Predicted 2D masks are saved in .npy file.
    Args:
        img_num (int): Number of 2D image to predict.
        vol_num (int): Number of 3d image (volume) to predict.
        slice_idx (string): Index of volume's slice to save after prediction.
        model (string): Model's name, possible options: "unet", "trans_unet", swin_unet"
        dim (string): Model's dimension, possible options: "2d", "3d"
    """

    if dim == "2d":
        image_2d_f = f"{const.DATASET_2D_PATH}/test_data/images/{img_num}_image.npy"
        image_2d = np.load(image_2d_f)
    if dim == "3d":
        image_3d_f = f"{const.DATASET_3D_PATH}/test_data/images/{vol_num}_vol_images.npy"
        image_3d = np.load(image_3d_f)

    pred_path = const.PREDICTIONS_PATH

    if model == "unet" and dim == "2d":
        unet_2d_path = f"{const.MODELS_PATH}/final/unet_2d_model.h5"
        # Attention UNet 2D
        pred_img_atten_2d = predict_by_model("unet", "2d", unet_2d_path, image_2d)
        file = pred_path + f"/{vol_num}_{slice_idx}_atten_2d.npy"
        np.save(file, pred_img_atten_2d)
        return

    if model == "unet" and dim == "3d":
        unet_3d_path = f"{const.MODELS_PATH}/final/unet_3d_model.h5"
        # Attention UNet 3D
        pred_img_atten_3d = predict_by_model("unet", "3d", unet_3d_path, image_3d)
        file = pred_path + f"/{vol_num}_{slice_idx}_atten_3d.npy"
        np.save(file, pred_img_atten_3d[slice_idx, :, :, :])
        return

    if model == "trans" and dim == "2d":
        trans_2d_path = f"{const.MODELS_PATH}/final/trans_unet_2d_model.h5"
        # TransUNet 2D
        pred_img_trans_2d = predict_by_model("trans_unet", "2d", trans_2d_path, image_2d)
        file = pred_path + f"/{vol_num}_{slice_idx}_trans_2d.npy"
        np.save(file, pred_img_trans_2d)
        return

    if model == "trans" and dim == "3d":
        trans_3d_path = f"{const.MODELS_PATH}/final/trans_unet_3d_model.h5"
        # TransUNet 3D
        pred_img_trans_3d = predict_by_model("trans_unet", "3d", trans_3d_path, image_3d)
        file = pred_path + f"/{vol_num}_{slice_idx}_trans_3d.npy"
        np.save(file, pred_img_trans_3d[slice_idx, :, :, :])
        return

    if model == "swin" and dim == "2d":
        swin_2d_path = f"{const.MODELS_PATH}/final/swin_unet_2d_model.h5"
        # Swin-UNet 2D
        pred_img_swin_2d = predict_by_model("swin_unet", "2d", swin_2d_path, image_2d)
        file = pred_path + f"/{vol_num}_{slice_idx}_swin_2d.npy"
        np.save(file, pred_img_swin_2d)
        return

def merge_mask(mask):
    """
    Merge multiple binary mask into one multi-class mask. Used for visualization.
    Args:
        mask (np.array): Mask to merge.
    Returns:
        mask (np.array): Merged mask.
    """
    mask_1 = np.where(mask[:, :, 0] == 1, 1, mask[:, :, 0])
    mask_2 = np.where(mask[:, :, 1] == 1, 2, mask[:, :, 1])
    mask_3 = np.where(mask[:, :, 2] == 1, 3, mask[:, :, 2])
    mask = mask_1 + mask_2 + mask_3
    return mask


def show_predictions(vol_num, slice_idx):
    """
    Loads and display predicted masks saved in .npy files. Same mask prediction is displayed as a result of
    following models: Attention UNet 2D, Attention UNet 3D, TransUNet 2D, TransUNet 3D and Swin-UNet 2D.
    Trained models' file names are constructed based on given volume and slice number.
    Args:
       vol_num (int): Number of volume.
       slice_idx (int): Number of slice in volume.
    """

    pred_path = const.PREDICTIONS_PATH
    image_3d_f = f"{const.DATASET_3D_PATH}/test_data/images/{vol_num}_vol_images.npy"
    mask_3d_f = f"{const.DATASET_3D_PATH}/test_data/masks/{vol_num}_vol_masks.npy"
    image_3d = np.load(image_3d_f)
    mask_3d = np.load(mask_3d_f)
    image_3d = image_3d[slice_idx, :, :, :]
    mask_3d = mask_3d[slice_idx, :, :, :]
    mask_3d = merge_mask(mask_3d)

    # Attention UNet 2D
    file = pred_path + f"/{vol_num}_{slice_idx}_atten_2d.npy"
    pred_img_atten_2d = np.load(file)
    pred_img_atten_2d = merge_mask(pred_img_atten_2d)

    # Attention UNet 3D
    file = pred_path + f"/{vol_num}_{slice_idx}_atten_3d.npy"
    pred_img_atten_3d = np.load(file)
    pred_img_atten_3d = merge_mask(pred_img_atten_3d)

    # TransUNet 2D
    file = pred_path + f"/{vol_num}_{slice_idx}_trans_2d.npy"
    pred_img_trans_2d = np.load(file)
    pred_img_trans_2d = merge_mask(pred_img_trans_2d)

    # TransUNet 3D
    file = pred_path + f"/{vol_num}_{slice_idx}_trans_3d.npy"
    pred_img_trans_3d = np.load(file)
    pred_img_trans_3d = merge_mask(pred_img_trans_3d)

    # Swin-UNet 2D
    file = pred_path + f"/{vol_num}_{slice_idx}_swin_2d.npy"
    pred_img_swin_2d = np.load(file)
    pred_img_swin_2d = merge_mask(pred_img_swin_2d)

    cmap = ListedColormap(['black', 'red', 'blue', 'purple'])

    plt.figure(figsize=(10, 10))
    plt.subplots_adjust(
        left=0.05,
        right=0.95,
        top=0.95,
        bottom=0.05,
        wspace=0.15,
        hspace=0.25
    )
    plt.subplot(331)
    plt.imshow(image_3d[:,:, 0], cmap='gray')
    plt.title('Image: FLAIR')
    plt.axis('off')
    plt.subplot(332)
    plt.imshow(image_3d[:,:, 1], cmap='gray')
    plt.axis('off')
    plt.title('Image: T1 contrast enhancement')
    plt.axis('off')
    plt.subplot(333)
    plt.imshow(mask_3d[:,:], cmap=cmap, vmin=0, vmax=3, interpolation='none')
    plt.title('True mask')
    plt.axis('off')
    plt.subplot(334)
    plt.imshow(pred_img_atten_2d[:,:], cmap=cmap, vmin=0, vmax=3, interpolation='none')
    plt.title('Predicted: Attention UNet 2D')
    plt.axis('off')
    plt.subplot(335)
    plt.imshow(pred_img_trans_2d[:,:], cmap=cmap, vmin=0, vmax=3, interpolation='none')
    plt.title('Predicted: TransUNet 2D')
    plt.axis('off')
    plt.subplot(336)
    plt.imshow(pred_img_swin_2d[:,:], cmap=cmap, vmin=0, vmax=3, interpolation='none')
    plt.title('Predicted: Swin-UNet 2D')
    plt.axis('off')
    plt.subplot(337)
    plt.imshow(pred_img_atten_3d[:,:], cmap=cmap, vmin=0, vmax=3, interpolation='none')
    plt.title('Predicted: Attention UNet 3D')
    plt.axis('off')
    plt.subplot(338)
    plt.imshow(pred_img_trans_3d[:,:], cmap=cmap, vmin=0, vmax=3, interpolation='none')
    plt.title('Predicted: TransUNet 3D')
    plt.axis('off')
    plt.show()


def predict_dice_confusion_matrix(model_file):
    """
    Loads a trained segmentation model, predicts on a predefined test image, computes Dice coefficients
    for each class combination, and visualizes the resulting confusion matrix.

    The confusion matrix rows correspond to predicted labels, columns correspond to true labels,
    and values are Dice coefficients between predictions and ground truth masks for different classes:
    NRC (Non-Enhancing Tumor Core), ED (Edema), ET (Enhancing Tumor), BG (Background).

    Displays a matplotlib figure showing the confusion matrix with Dice coefficients.

    Args:
       model_file (str): Path to the trained model file (HDF5 format) to be loaded.
    """

    print("Model's path: ", model_file)
    custom_objects = build_custom_objects()
    model = load_model(model_file, custom_objects=custom_objects)

    img_num = const.PREDICT_PARAMS[const.PREDICT_IMAGE_NUM]
    if const.SELECTED_DIMENSIONS == const.DIMENSIONS[const.THREE_DIMENSIONAL]:
        img_file = img_num + "_vol_images.npy"
        mask_file = img_num + "_vol_masks.npy"
    else:
        img_file = img_num + "_image.npy"
        mask_file = img_num + "_mask.npy"

    img_path = os.path.join(const.TEST_IMAGE_DIR, img_file)
    mask_path = os.path.join(const.TEST_MASK_DIR, mask_file)
    print("Tested image: ", img_path)
    print("True mask: ", mask_path)
    test_image = np.load(img_path)
    test_image = np.expand_dims(test_image, axis=0)
    true_mask = np.load(mask_path)
    true_mask = np.expand_dims(true_mask, axis=0)
    true_mask = tf.convert_to_tensor(true_mask, dtype=tf.float32)

    # Run prediction
    predictions = model.predict(test_image)

    # Save prediction metrics
    true_nrc_pred_nrc = metric.dice_coeff_nrc(true_mask, predictions)
    true_nrc_pred_ed = metric.dice_true_nrc_pred_ed(true_mask, predictions)
    true_nrc_pred_et = metric.dice_true_nrc_pred_et(true_mask, predictions)
    true_nrc_pred_bg = metric.dice_true_nrc_pred_bg(true_mask, predictions)
    true_ed_pred_nrc = metric.dice_true_ed_pred_nrc(true_mask, predictions)
    true_ed_pred_ed = metric.dice_coeff_ed(true_mask, predictions)
    true_ed_pred_et = metric.dice_true_ed_pred_et(true_mask, predictions)
    true_ed_pred_bg = metric.dice_true_ed_pred_bg(true_mask, predictions)
    true_et_pred_nrc = metric.dice_true_et_pred_nrc(true_mask, predictions)
    true_et_pred_ed = metric.dice_true_et_pred_ed(true_mask, predictions)
    true_et_pred_et = metric.dice_coeff_et(true_mask, predictions)
    true_et_pred_bg = metric.dice_true_et_pred_bg(true_mask, predictions)
    true_bg_pred_nrc = metric.dice_true_bg_pred_nrc(true_mask, predictions)
    true_bg_pred_ed = metric.dice_true_bg_pred_ed(true_mask, predictions)
    true_bg_pred_et = metric.dice_true_bg_pred_et(true_mask, predictions)
    true_bg_pred_bg = metric.dice_coeff_bg(true_mask, predictions)

    print("true_nrc_pred_nrc: ", true_nrc_pred_nrc)
    print("true_nrc_pred_ed: ", true_nrc_pred_ed)
    print("true_nrc_pred_et: ", true_nrc_pred_et)
    print("true_nrc_pred_bg: ", true_nrc_pred_bg)

    print("true_ed_pred_nrc: ", true_ed_pred_nrc)
    print("true_ed_pred_ed: ", true_ed_pred_ed)
    print("true_ed_pred_et: ", true_ed_pred_et)
    print("true_ed_pred_bg: ", true_ed_pred_bg)

    print("true_et_pred_nrc: ", true_et_pred_nrc)
    print("true_et_pred_ed: ", true_ed_pred_ed)
    print("true_et_pred_et: ", true_et_pred_et)
    print("true_et_pred_bg: ", true_et_pred_bg)

    print("true_bg_pred_nrc: ", true_bg_pred_nrc)
    print("true_bg_pred_ed: ", true_bg_pred_ed)
    print("true_bg_pred_et: ", true_bg_pred_et)
    print("true_bg_pred_bg: ", true_bg_pred_bg)

    # Create confusion matrix
    conf_matrix = np.zeros((4, 4), dtype=np.float16)

    conf_matrix[0, 0] = true_nrc_pred_nrc
    conf_matrix[0, 1] = true_nrc_pred_et
    conf_matrix[0, 2] = true_nrc_pred_ed
    conf_matrix[0, 3] = true_nrc_pred_bg
    conf_matrix[1, 0] = true_ed_pred_nrc
    conf_matrix[1, 1] = true_ed_pred_ed
    conf_matrix[1, 2] = true_ed_pred_et
    conf_matrix[1, 3] = true_ed_pred_bg
    conf_matrix[2, 0] = true_et_pred_nrc
    conf_matrix[2, 1] = true_et_pred_ed
    conf_matrix[2, 2] = true_et_pred_et
    conf_matrix[2, 3] = true_et_pred_bg
    conf_matrix[3, 0] = true_bg_pred_nrc
    conf_matrix[3, 1] = true_bg_pred_ed
    conf_matrix[3, 2] = true_bg_pred_et
    conf_matrix[3, 3] = true_bg_pred_bg

    # Display confusion matrix
    classes = ["NRC", "ED", "ET", "BG"]
    fig, ax = plt.subplots(figsize=(8, 8))
    plt.imshow(conf_matrix, cmap='Blues', interpolation='nearest')
    cbar = plt.colorbar()
    cbar.set_label("Dice Coefficient", fontsize=14)

    ax.set_xticks(ticks=np.arange(len(classes)))
    ax.set_xticklabels(classes)
    ax.xaxis.set_ticks_position('top')
    ax.xaxis.set_label_position('top')

    ax.set_yticks(ticks=np.arange(len(classes)))
    ax.set_yticklabels(classes)

    plt.ylabel("Predicted Label", fontsize=12)
    plt.xlabel("True Label", fontsize=12)
    model = "Model"
    fig.suptitle(f"{model}: Confusion Matrix", ha='center', fontweight='bold', fontsize=16)

    for i in range(conf_matrix.shape[0]):
        for j in range(conf_matrix.shape[1]):
            ax.text(j, i, str(conf_matrix[i, j]), ha='center', va='center', fontsize=12, color="black")

    plt.show()


def predict_pixel_confusion_matrix(model_file, dim):
    """
    Loads a trained segmentation model, predicts on a predefined test image, computes sum of
    true positive predicted pixels/true pixels for each class combination
    and visualizes the resulting confusion matrix.

    The confusion matrix rows correspond to predicted labels, columns correspond to true labels,
    and values are Dice coefficients between predictions and ground truth masks for different classes:
    NRC (Non-Enhancing Tumor Core), ED (Edema), ET (Enhancing Tumor), BG (Background).

    Displays a matplotlib figure showing the confusion matrix with pixels coefficient.

    Args:
       model_file (str): Path to the trained model file (HDF5 format) to be loaded.
       dim (str): Dimension of model, possible values: "2d", "3d".
    """

    print("Model's path: ", model_file)
    custom_objects = build_custom_objects()
    model = load_model(model_file, custom_objects=custom_objects)

    if dim == "3d":
        test_img_dir = f"{const.DATASET_3D_PATH}/test_data/images"
        test_mask_dir = f"{const.DATASET_3D_PATH}/test_data/masks"
        img_suffix = "_vol_images.npy"
        mask_suffix = "_vol_masks.npy"
        idx1 = 331
        idx2 = 369
    elif dim == "2d":
        test_img_dir = f"{const.DATASET_2D_PATH}/test_data/images"
        test_mask_dir = f"{const.DATASET_2D_PATH}/test_data/masks"
        img_suffix = "_image.npy"
        mask_suffix = "_mask.npy"
        idx1 = 42508
        idx2 = 47232
    else:
        return "Bad dimension"

    print("Directory of test dataset: ", test_img_dir)

    sum_true_nrc_pred_nrc = 0
    sum_true_nrc_pred_ed = 0
    sum_true_nrc_pred_et = 0
    sum_true_nrc_pred_bg = 0
    sum_true_ed_pred_nrc = 0
    sum_true_ed_pred_ed = 0
    sum_true_ed_pred_et = 0
    sum_true_ed_pred_bg = 0
    sum_true_et_pred_nrc = 0
    sum_true_et_pred_ed = 0
    sum_true_et_pred_et = 0
    sum_true_et_pred_bg = 0
    sum_true_bg_pred_nrc = 0
    sum_true_bg_pred_ed = 0
    sum_true_bg_pred_et = 0
    sum_true_bg_pred_bg = 0

    for img_num in range(idx1, idx2):
        img_file = str(img_num) + img_suffix
        mask_file = str(img_num) + mask_suffix
        img_path = os.path.join(test_img_dir, img_file)
        mask_path = os.path.join(test_mask_dir, mask_file)
        #Load image and mask
        test_image = np.load(img_path)
        test_image = np.expand_dims(test_image, axis=0)
        true_mask = np.load(mask_path)
        true_mask = tf.convert_to_tensor(true_mask, dtype=tf.float32)

        # Run prediction
        predictions = model.predict(test_image)

        pred_labels = tf.argmax(predictions, axis=-1)
        pred_mask = tf.one_hot(pred_labels, depth=predictions.shape[-1], dtype=tf.float32)
        pred_mask = np.squeeze(pred_mask, axis=0)

        true_nrc_pred_nrc = np.sum((true_mask[..., 0] == 1) & (pred_mask[..., 0] == 1))
        true_nrc_pred_ed = np.sum((true_mask[..., 0] == 1) & (pred_mask[..., 1] == 1))
        true_nrc_pred_et = np.sum((true_mask[..., 0] == 1) & (pred_mask[..., 2] == 1))
        true_nrc_pred_bg = np.sum((true_mask[..., 0] == 1) & (pred_mask[..., 3] == 1))

        true_ed_pred_nrc = np.sum((true_mask[..., 1] == 1) & (pred_mask[..., 0] == 1))
        true_ed_pred_ed = np.sum((true_mask[..., 1] == 1) & (pred_mask[..., 1] == 1))
        true_ed_pred_et = np.sum((true_mask[..., 1] == 1) & (pred_mask[..., 2] == 1))
        true_ed_pred_bg = np.sum((true_mask[..., 1] == 1) & (pred_mask[..., 3] == 1))

        true_et_pred_nrc = np.sum((true_mask[..., 2] == 1) & (pred_mask[..., 0] == 1))
        true_et_pred_ed = np.sum((true_mask[..., 2] == 1) & (pred_mask[..., 1] == 1))
        true_et_pred_et = np.sum((true_mask[..., 2] == 1) & (pred_mask[..., 2] == 1))
        true_et_pred_bg = np.sum((true_mask[..., 2] == 1) & (pred_mask[..., 3] == 1))

        true_bg_pred_nrc = np.sum((true_mask[..., 3] == 1) & (pred_mask[..., 0] == 1))
        true_bg_pred_ed = np.sum((true_mask[..., 3] == 1) & (pred_mask[..., 1] == 1))
        true_bg_pred_et = np.sum((true_mask[..., 3] == 1) & (pred_mask[..., 2] == 1))
        true_bg_pred_bg = np.sum((true_mask[..., 3] == 1) & (pred_mask[..., 3] == 1))

        sum_true_nrc_pred_nrc += true_nrc_pred_nrc
        sum_true_nrc_pred_ed += true_nrc_pred_ed
        sum_true_nrc_pred_et += true_nrc_pred_et
        sum_true_nrc_pred_bg += true_nrc_pred_bg

        sum_true_ed_pred_nrc += true_ed_pred_nrc
        sum_true_ed_pred_ed += true_ed_pred_ed
        sum_true_ed_pred_et += true_ed_pred_et
        sum_true_ed_pred_bg += true_ed_pred_bg

        sum_true_et_pred_nrc += true_et_pred_nrc
        sum_true_et_pred_ed += true_et_pred_ed
        sum_true_et_pred_et += true_et_pred_et
        sum_true_et_pred_bg += true_et_pred_bg

        sum_true_bg_pred_nrc += true_bg_pred_nrc
        sum_true_bg_pred_ed += true_bg_pred_ed
        sum_true_bg_pred_et += true_bg_pred_et
        sum_true_bg_pred_bg += true_bg_pred_bg

    print("sum_true_nrc_pred_nrc: ", sum_true_nrc_pred_nrc)
    print("sum_true_nrc_pred_ed: ", sum_true_nrc_pred_ed)
    print("sum_true_nrc_pred_et: ", sum_true_nrc_pred_et)
    print("sum_true_nrc_pred_bg: ", sum_true_nrc_pred_bg)
    sum_true_nrc = sum_true_nrc_pred_nrc + sum_true_nrc_pred_ed + sum_true_nrc_pred_et + sum_true_nrc_pred_bg
    print("sum_true_nrc: ", sum_true_nrc)
    coeff_true_nrc_pred_nrc = sum_true_nrc_pred_nrc/sum_true_nrc
    coeff_true_nrc_pred_ed = sum_true_nrc_pred_ed/sum_true_nrc
    coeff_true_nrc_pred_et = sum_true_nrc_pred_et/sum_true_nrc
    coeff_true_nrc_pred_bg = sum_true_nrc_pred_bg/sum_true_nrc
    print("coeff_true_nrc_pred_nrc: ", coeff_true_nrc_pred_nrc)
    print("coeff_true_nrc_pred_ed: ", coeff_true_nrc_pred_ed)
    print("coeff_true_nrc_pred_et: ", coeff_true_nrc_pred_et)
    print("coeff_true_nrc_pred_bg: ", coeff_true_nrc_pred_bg)
    print("")

    print("sum_true_ed_pred_nrc: ", sum_true_ed_pred_nrc)
    print("sum_true_ed_pred_ed: ", sum_true_ed_pred_ed)
    print("sum_true_ed_pred_et: ", sum_true_ed_pred_et)
    print("sum_true_ed_pred_bg: ", sum_true_ed_pred_bg)
    sum_true_ed = sum_true_ed_pred_nrc + sum_true_ed_pred_ed + sum_true_ed_pred_et + sum_true_ed_pred_bg
    print("sum_true_ed: ", sum_true_ed)
    coeff_true_ed_pred_nrc = sum_true_ed_pred_nrc/sum_true_ed
    coeff_true_ed_pred_ed = sum_true_ed_pred_ed/sum_true_ed
    coeff_true_ed_pred_et = sum_true_ed_pred_et/sum_true_ed
    coeff_true_ed_pred_bg = sum_true_ed_pred_bg/sum_true_ed
    print("coeff_true_ed_pred_nrc: ", coeff_true_ed_pred_nrc)
    print("coeff_true_ed_pred_ed: ", coeff_true_ed_pred_ed)
    print("coeff_true_ed_pred_et: ", coeff_true_ed_pred_et)
    print("coeff_true_ed_pred_bg: ", coeff_true_ed_pred_bg)
    print("")

    print("sum_true_et_pred_nrc: ", sum_true_et_pred_nrc)
    print("sum_true_et_pred_ed: ", sum_true_et_pred_ed)
    print("sum_true_et_pred_et: ", sum_true_et_pred_et)
    print("sum_true_et_pred_bg: ", sum_true_et_pred_bg)
    sum_true_et = sum_true_et_pred_nrc + sum_true_et_pred_ed + sum_true_et_pred_et + sum_true_et_pred_bg
    print("sum_true_et: ",  sum_true_et)
    coeff_true_et_pred_nrc = sum_true_et_pred_nrc/sum_true_et
    coeff_true_et_pred_ed = sum_true_et_pred_ed/sum_true_et
    coeff_true_et_pred_et = sum_true_et_pred_et/sum_true_et
    coeff_true_et_pred_bg = sum_true_et_pred_bg/sum_true_et
    print("coeff_true_et_pred_nrc: ", coeff_true_et_pred_nrc)
    print("coeff_true_et_pred_ed: ", coeff_true_et_pred_ed)
    print("coeff_true_et_pred_et: ", coeff_true_et_pred_et)
    print("coeff_true_et_pred_bg: ", coeff_true_et_pred_bg)
    print("")

    print("sum_true_bg_pred_nrc: ", sum_true_bg_pred_nrc)
    print("sum_true_bg_pred_ed: ", sum_true_bg_pred_ed)
    print("sum_true_bg_pred_et: ", sum_true_bg_pred_et)
    print("sum_true_bg_pred_bg: ", sum_true_bg_pred_bg)
    sum_true_bg = sum_true_bg_pred_nrc + sum_true_bg_pred_ed + sum_true_bg_pred_et + sum_true_bg_pred_bg
    print("sum_true_bg: ", sum_true_bg)
    coeff_true_bg_pred_nrc = sum_true_bg_pred_nrc/sum_true_bg
    coeff_true_bg_pred_ed = sum_true_bg_pred_ed/sum_true_bg
    coeff_true_bg_pred_et = sum_true_bg_pred_et/sum_true_bg
    coeff_true_bg_pred_bg = sum_true_bg_pred_bg/sum_true_bg
    print("coeff_true_bg_pred_nrc: ", coeff_true_bg_pred_nrc)
    print("coeff_true_bg_pred_ed: ", coeff_true_bg_pred_ed)
    print("coeff_true_bg_pred_et: ", coeff_true_bg_pred_et)
    print("coeff_true_bg_pred_bg: ", coeff_true_bg_pred_bg)

    # Create confusion matrix
    conf_matrix = np.zeros((4, 4), dtype=np.float16)

    conf_matrix[0, 0] = round(coeff_true_nrc_pred_nrc, 5)
    conf_matrix[0, 1] = round(coeff_true_nrc_pred_ed, 5)
    conf_matrix[0, 2] = round(coeff_true_nrc_pred_et, 5)
    conf_matrix[0, 3] = round(coeff_true_nrc_pred_bg, 5)
    conf_matrix[1, 0] = round(coeff_true_ed_pred_nrc, 5)
    conf_matrix[1, 1] = round(coeff_true_ed_pred_ed, 5)
    conf_matrix[1, 2] = round(coeff_true_ed_pred_et, 5)
    conf_matrix[1, 3] = round(coeff_true_ed_pred_bg, 5)
    conf_matrix[2, 0] = round(coeff_true_et_pred_nrc, 5)
    conf_matrix[2, 1] = round(coeff_true_et_pred_ed, 5)
    conf_matrix[2, 2] = round(coeff_true_et_pred_et, 5)
    conf_matrix[2, 3] = round(coeff_true_et_pred_bg, 5)
    conf_matrix[3, 0] = round(coeff_true_bg_pred_nrc, 5)
    conf_matrix[3, 1] = round(coeff_true_bg_pred_ed, 5)
    conf_matrix[3, 2] = round(coeff_true_bg_pred_et, 5)
    conf_matrix[3, 3] = round(coeff_true_bg_pred_bg, 5)

    # Display confusion matrix
    classes = ["NRC", "ED", "ET", "BG"]
    fig, ax = plt.subplots(figsize=(8, 7))
    plt.subplots_adjust(left=0.07, right=0.98, top=0.80, bottom=0.05)
    cmap = cm.get_cmap('Blues', 256)
    light_blues = cm.colors.ListedColormap(cmap(np.linspace(0.0, 0.9, 256)))
    plt.imshow(conf_matrix, cmap=light_blues, interpolation='nearest')
    cbar = plt.colorbar()
    cbar.set_label("Normalized Number of Pixels", fontsize=14)
    cbar.set_ticks(np.linspace(0, 1, 11))

    ax.set_xticks(ticks=np.arange(len(classes)))
    ax.set_xticklabels(classes)
    ax.xaxis.set_ticks_position('top')
    ax.xaxis.set_label_position('top')
    ax.set_yticks(ticks=np.arange(len(classes)))
    ax.set_yticklabels(classes)

    plt.xlabel("Predicted Label", fontsize=12,labelpad=15, fontweight='bold')
    plt.ylabel("True Label", fontsize=12, labelpad=15, fontweight='bold')
    fig.suptitle(f"TransUNet 3D: Confusion Matrix", ha='center', fontweight='bold', fontsize=16, x=0.5, y=0.95)

    for i in range(conf_matrix.shape[0]):
        for j in range(conf_matrix.shape[1]):
            ax.text(j, i, str(conf_matrix[i, j]), ha='center', va='center', fontsize=12, color="black")

    plt.show()
