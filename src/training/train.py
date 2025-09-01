import const
import json
import time
import os
import sys
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.callbacks import LearningRateScheduler

# Models
from model.atten_unet_2d_model import attention_unet_2d_model
from model.atten_unet_3d_model import attention_unet_3d_model
from model.trans_unet_2d_model import trans_unet_2d_model
from model.trans_unet_3d_model import trans_unet_3d_model
from model.swin_unet_2d_model import swin_unet_2d_model
from model.swin_unet_3d_model import swin_unet_3d_model

# Training functions
from training import data_loader as dl
from training import loss_func as loss
from training import metrics_func as metric


def train_model():
    """
    Start model training based on setup parameters.
    """
    model_name = f"{const.SELECTED_MODEL}_{const.SELECTED_DIMENSIONS}d"
    model_5h_file = const.MODEL_PATH + "/" + model_name + "_" + str(const.EPOCHS_NUM) + "ep" + "_model.h5"
    model_bw_5h_file = const.MODEL_PATH + "/" + model_name + "_" + str(const.EPOCHS_NUM) + "ep" + "_bw_model.h5"
    model_keras_file = const.MODEL_PATH + "/" + model_name + "_" + str(const.EPOCHS_NUM) + "ep" + "_model.keras"
    history_file = const.MODEL_PATH + "/" + model_name + "_" + str(const.EPOCHS_NUM) + "ep" + "_history.json"

    # ===== 1. CREATE MODEL =====

    selected_dimension = const.SELECTED_DIMENSIONS
    selected_model = const.SELECTED_MODEL
    if not selected_dimension or not selected_model or selected_model not in const.MODEL_TYPES:
        print("Something is wrong with config! Exiting script")
        sys.exit(1)

    model: Model = None
    # 2D models
    if selected_dimension == const.DIMENSIONS[const.TWO_DIMENSIONAL]:
        if selected_model == const.UNET:
            model = attention_unet_2d_model((128, 128, 2), 4)
        elif selected_model == const.SWIN_UNET:
            model = swin_unet_2d_model((128, 128, 2), 4)
        elif selected_model == const.TRANS_UNET:
            model = trans_unet_2d_model((128, 128, 2), 4)
    # 3D models
    elif selected_dimension == const.DIMENSIONS[const.THREE_DIMENSIONAL]:
        if selected_model == const.UNET:
            model = attention_unet_3d_model((128, 128, 128, 2), 4)
        elif selected_model == const.SWIN_UNET:
            model = swin_unet_3d_model((128, 128, 128, 2), 4)
        elif selected_model == const.TRANS_UNET:
            model = trans_unet_3d_model((128, 128, 128, 2), 4)
    else:
        print("Incorrect dimension! Exiting script")
        sys.exit(1)

    # ===== 2. COMPILE MODEL =====

    if model is None:
        print("Model not created! Exiting script")
        sys.exit(1)

    loss_func = loss.calculate_combined_cce_dice_loss
    if selected_model == const.SWIN_UNET:
        lr = 3 * 1e-4
    else:
        lr = 1e-3

    model.compile(
       optimizer=tf.keras.optimizers.legacy.Adam(learning_rate = lr),
       loss=loss_func,
       metrics=[
           metric.dice_coeff_mean,
           metric.dice_coeff_nrc,
           metric.dice_coeff_ed,
           metric.dice_coeff_et,
           metric.dice_coeff_bg,
           metric.iou_mean
       ]
    )

    # === Model Summary ===
    model.summary()
    print("Optimizer:", model.optimizer)
    print("Loss:", model.loss)
    print("Metrics:", model.metrics)
    print("Learning rate:", model.optimizer.learning_rate.numpy())

    # ===== 3. SET CALLBACK FUNCTIONS =====

    # === Monitor loss ===
    loss_monitor_callback = loss.LossMonitor(every_n_epochs=1)

    # === Early stopping ===
    early_stopping = EarlyStopping(
        monitor='val_loss',
        patience=8
    )

    # === Checkpoint for best weights ===
    checkpoint = tf.keras.callbacks.ModelCheckpoint(model_bw_5h_file, monitor="val_loss", mode="min",
                                                    save_best_only=True, verbose=1)

    callbacks = [loss_monitor_callback, early_stopping, checkpoint, metric.DiceCallback(), metric.IoUCallback()]

    # === Learning rate scheduler ===
    def set_lr_scheduler(threshold, lr2):
        def lr_scheduler(epoch, lr):
            if (epoch + 1) < threshold:
                return lr
            else:
                return lr2
        return lr_scheduler

    if selected_model == const.UNET and selected_dimension == const.DIMENSIONS[const.TWO_DIMENSIONAL]:
        lr_scheduler_cb = LearningRateScheduler(set_lr_scheduler(26, 3 * 1e-4), verbose=1)
        callbacks.append(lr_scheduler_cb)
    elif selected_model == const.TRANS_UNET and selected_dimension == const.DIMENSIONS[const.TWO_DIMENSIONAL]:
        lr_scheduler_cb = LearningRateScheduler(set_lr_scheduler(11, 3 * 1e-4), verbose=1)
        callbacks.append(lr_scheduler_cb)
    elif selected_model == const.SWIN_UNET and selected_dimension == const.DIMENSIONS[const.TWO_DIMENSIONAL]:
        lr_scheduler_cb = LearningRateScheduler(set_lr_scheduler(16, 1 * 1e-4), verbose=1)
        callbacks.append(lr_scheduler_cb)
    elif selected_model == const.UNET and selected_dimension == const.DIMENSIONS[const.THREE_DIMENSIONAL]:
        lr_scheduler_cb = LearningRateScheduler(set_lr_scheduler(11, 3 * 1e-4), verbose=1)
        callbacks.append(lr_scheduler_cb)
    elif selected_model == const.TRANS_UNET and selected_dimension == const.DIMENSIONS[const.THREE_DIMENSIONAL]:
        lr_scheduler_cb = LearningRateScheduler(set_lr_scheduler(11, 3 * 1e-4), verbose=1)
        callbacks.append(lr_scheduler_cb)

    # ===== 4. FIT MODEL =====

    train_dataset = dl.get_dataset(const.TRAIN_IMAGE_DIR, const.TRAIN_MASK_DIR, const.BATCH_SIZE, data_dim=const.SELECTED_DIMENSIONS)
    val_dataset = dl.get_dataset(const.VAL_IMAGE_DIR, const.VAL_MASK_DIR, const.BATCH_SIZE, data_dim=const.SELECTED_DIMENSIONS)

    train_samples_num = dl.get_num_of_train_samples()
    steps_per_epoch = train_samples_num // const.BATCH_SIZE
    val_samples_num = dl.get_num_of_val_samples()
    validation_steps=val_samples_num // const.BATCH_SIZE

    start_time = time.time()

    history = model.fit(
        train_dataset,
        validation_data=val_dataset,
        epochs=const.EPOCHS_NUM,
        steps_per_epoch = steps_per_epoch,
        validation_steps = validation_steps,
        callbacks=callbacks
    )

    end_time = time.time()
    print(f"Training time: {end_time - start_time} seconds")

    # ===== 5. SAVE =====
    # Save model and training history

    if os.path.exists(model_5h_file):
        print(f"File {model_5h_file} already exists. Overwriting...")
        os.remove(model_5h_file)
    model.save(model_5h_file)

    if os.path.exists(model_keras_file):
        print(f"File {model_keras_file} already exists. Overwriting...")
        os.remove(model_keras_file)
    model.save(model_keras_file)

    try:
        history_serialized = {key: [float(value) for value in values] for key, values in history.history.items()}
        with open(history_file, 'w') as f:
            json.dump(history_serialized, f)
        print(f"Training history saved to {history_file}.")
    except Exception as e:
        print(f"Failed to save serialized training history: {e}")
        with open(history_file, 'w') as f:
            json.dump(str(history.history), f)
