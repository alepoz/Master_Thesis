from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, concatenate, Conv2DTranspose, \
    BatchNormalization, Dropout, Activation

kernel_init = 'he_uniform'

################################################################
#Note: Ultimately, UNet 2D model was not used in Master Thesis

##### MODEL STRUCTURE #####

# UNet 2D Model
def simple_unet_model(input_shape, num_classes):
    """
    Build a simple UNet 2D model for multi-class segmentation.

    Args:
        input_shape (tuple): shape including 3 dimensions:
            img_height (int): height of the input 2D image
            img_width (int): width of the input 2D image
            img_channels (int): number of input channels
        num_classes (int): number of segmentation classes
    Returns:
        model (keras Model): UNet 2D model including all layers
    """

    img_height, img_width, img_channels = input_shape
    input_layer = Input((img_height, img_width, img_channels))
    inputs = input_layer

    ### ENCODER ###

    # Block 1
    conv1 = Conv2D(16, (3, 3), kernel_initializer=kernel_init, padding='same')(inputs)
    conv1 = BatchNormalization()(conv1)
    conv1 = Activation('relu')(conv1)
    conv1 = Dropout(0.1)(conv1)
    conv1 = Conv2D(16, (3, 3), kernel_initializer=kernel_init, padding='same')(conv1)
    conv1 = BatchNormalization()(conv1)
    conv1 = Activation('relu')(conv1)
    pool1 = MaxPooling2D(pool_size=(2, 2))(conv1)

    # Block 2
    conv2 = Conv2D(32, (3, 3), kernel_initializer=kernel_init, padding='same')(pool1)
    conv2 = BatchNormalization()(conv2)
    conv2 = Activation('relu')(conv2)
    conv2 = Dropout(0.1)(conv2)
    conv2 = Conv2D(32, (3, 3), kernel_initializer=kernel_init, padding='same')(conv2)
    conv2 = BatchNormalization()(conv2)
    conv2 = Activation('relu')(conv2)
    pool2 = MaxPooling2D(pool_size=(2, 2))(conv2)
    pool2 = Dropout(0.1)(pool2)

    # Block 3
    conv3 = Conv2D(64, (3, 3), kernel_initializer=kernel_init, padding='same')(pool2)
    conv3 = BatchNormalization()(conv3)
    conv3 = Activation('relu')(conv3)
    conv3 = Dropout(0.2)(conv3)
    conv3 = Conv2D(64, (3, 3), kernel_initializer=kernel_init, padding='same')(conv3)
    conv3 = BatchNormalization()(conv3)
    conv3 = Activation('relu')(conv3)
    pool3 = MaxPooling2D(pool_size=(2, 2))(conv3)
    pool3 = Dropout(0.2)(pool3)

    # Block 4
    conv4 = Conv2D(128, (3, 3), kernel_initializer=kernel_init, padding='same')(pool3)
    conv4 = BatchNormalization()(conv4)
    conv4 = Activation('relu')(conv4)
    conv4 = Dropout(0.2)(conv4)
    conv4 = Conv2D(128, (3, 3), kernel_initializer=kernel_init, padding='same')(conv4)
    conv4 = BatchNormalization()(conv4)
    conv4 = Activation('relu')(conv4)
    pool4 = MaxPooling2D(pool_size=(2, 2))(conv4)
    pool4 = Dropout(0.2)(pool4)

    # Block 5 (bridge)
    conv5 = Conv2D(256, (3, 3), kernel_initializer=kernel_init, padding='same')(pool4)
    conv5 = BatchNormalization()(conv5)
    conv5 = Activation('relu')(conv5)
    conv5 = Dropout(0.2)(conv5)
    conv5 = Dropout(0.25)(conv5)
    conv5 = Conv2D(256, (3, 3), kernel_initializer=kernel_init, padding='same')(conv5)
    conv5 = BatchNormalization()(conv5)
    conv5 = Activation('relu')(conv5)

    ### DECODER ###

    # Block 4
    uconv4 = Conv2DTranspose(128, (2, 2), strides=(2, 2), padding='same')(conv5)
    concat = concatenate([uconv4, conv4])
    uconv4 = Conv2D(128, (3, 3), kernel_initializer=kernel_init, padding='same')(concat)
    uconv4 = BatchNormalization()(uconv4)
    uconv4 = Activation('relu')(uconv4)
    uconv4 = Dropout(0.2)(uconv4)
    uconv4 = Conv2D(128, (3, 3), kernel_initializer=kernel_init, padding='same')(uconv4)
    uconv4 = BatchNormalization()(uconv4)
    uconv4 = Activation('relu')(uconv4)

    # Block 3
    uconv3 = Conv2DTranspose(64, (2, 2), strides=(2, 2), padding='same')(uconv4)
    concat = concatenate([uconv3, conv3])
    uconv3 = Conv2D(64, (3, 3), kernel_initializer=kernel_init, padding='same')(concat)
    uconv3 = BatchNormalization()(uconv3)
    uconv3 = Activation('relu')(uconv3)
    uconv3 = Dropout(0.2)(uconv3)
    uconv3 = Conv2D(64, (3, 3), kernel_initializer=kernel_init, padding='same')(uconv3)
    uconv3 = BatchNormalization()(uconv3)
    uconv3 = Activation('relu')(uconv3)

    # Block 2
    uconv2 = Conv2DTranspose(32, (2, 2), strides=(2, 2), padding='same')(uconv3)
    concat = concatenate([uconv2, conv2])
    uconv2 = Conv2D(32, (3, 3), kernel_initializer=kernel_init, padding='same')(concat)
    uconv2 = BatchNormalization()(uconv2)
    uconv2 = Activation('relu')(uconv2)
    uconv2 = Dropout(0.1)(uconv2)
    uconv2 = Conv2D(32, (3, 3), kernel_initializer=kernel_init, padding='same')(uconv2)
    uconv2 = BatchNormalization()(uconv2)
    uconv2 = Activation('relu')(uconv2)

    # Block 1
    uconv1 = Conv2DTranspose(16, (2, 2), strides=(2, 2), padding='same')(uconv2)
    concat = concatenate([uconv1, conv1], axis=3)
    uconv1 = Conv2D(16, (3, 3), kernel_initializer=kernel_init, padding='same')(concat)
    uconv1 = BatchNormalization()(uconv1)
    uconv1 = Activation('relu')(uconv1)
    uconv1 = Dropout(0.1)(uconv1)
    uconv1 = Conv2D(16, (3, 3), kernel_initializer=kernel_init, padding='same')(uconv1)
    uconv1 = BatchNormalization()(uconv1)
    uconv1 = Activation('relu')(uconv1)

    outputs = Conv2D(num_classes, (1, 1), activation='softmax')(uconv1)

    model = Model(inputs=[input_layer], outputs=[outputs])

    return model




