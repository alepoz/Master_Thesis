from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, concatenate, Conv2DTranspose, \
    BatchNormalization, Dropout, Add, Activation
from model.atten_unet_2d_model import attention_gate

kernel_init = 'he_uniform'

################################################################
#Note: Ultimately, Residual Attention UNet 2D model was not used in Master Thesis

def downsampling_res_block(block_n, filter_n, drop_fac, inputs):
    """
    Implements single downsampling (encoder) block in Residual Attention UNet 2D

    Args:
        block_n (int): block's number, used for layer naming
        filter_n (int): number of filters applied in convolution
        drop_fac (float): factor of dropped neurons in Dropout layer, number from scope <0, 1> or None
        inputs (tf.Tensor): input data to block
    Returns:
        conv (tf.Tensor): output of convolution layer (used in skip connection)
        pool (tf.Tensor): output of max pooling layer forwarded to deeper layer
    """

    conv = Conv2D(filter_n, (3, 3), kernel_initializer=kernel_init, padding='same', name=f"enc_b{block_n}_conv1")(inputs)
    conv = BatchNormalization()(conv)
    conv = Activation('relu')(conv)
    if drop_fac:
        conv = Dropout(0.1)(conv)
    conv = Conv2D(filter_n, (3, 3), kernel_initializer=kernel_init, padding='same', name=f"enc_b{block_n}_conv2")(conv)
    conv = BatchNormalization()(conv)
    # Residual Connection
    shortcut = Conv2D(filter_n, (1, 1), kernel_initializer='he_normal', padding='same', name=f"enc_b{block_n}_shortcut")(inputs)
    shortcut = BatchNormalization()(shortcut)
    conv = Add()([conv, shortcut])
    conv = Activation('relu')(conv)
    pool = MaxPooling2D(pool_size=(2, 2), name=f"enc_b{block_n}_maxpool")(conv)

    return conv, pool


def upsampling_ag_res_block(block_n, filter_n, drop_fac, inputs, skip_conn):
    """
    Implements single upsampling (decoder) block in Residual Attention UNet 2D

    Args:
        block_n (int): block's number, used for layer naming
        filter_n (int): number of filters applied in convolution
        drop_fac (float): factor of dropped neurons in Dropout layer, number from scope <0, 1> or None
        inputs (tf.Tensor): input data to block
        skip_conn (tf.Tensor): skip connection signal from downsampling block
    Returns:
        uconv (tf.Tensor): output of convolution layer forwarded to shallower layer
    """
    uconv = Conv2DTranspose(filter_n, (2, 2), strides=(2, 2), padding='same', name=f"dec_b{block_n}_convTrans")(inputs)
    attn = attention_gate(uconv, skip_conn, filters_n=filter_n)
    concat = concatenate([uconv, attn])
    uconv = Conv2D(filter_n, (3, 3), kernel_initializer=kernel_init, padding='same', name=f"dec_b{block_n}_conv1")(concat)
    uconv = BatchNormalization()(uconv)
    uconv = Activation('relu')(uconv)
    uconv = Dropout(drop_fac)(uconv)
    uconv = Conv2D(filter_n, (3, 3), kernel_initializer=kernel_init, padding='same', name=f"dec_b{block_n}_conv2")(uconv)
    uconv = BatchNormalization()(uconv)
    # Residual Connection
    shortcut = Conv2D(filter_n, (1, 1), kernel_initializer=kernel_init, padding='same', name=f"dec_b{block_n}_shortcut")(concat)
    shortcut = BatchNormalization()(shortcut)
    uconv = Add()([uconv, shortcut])
    uconv = Activation('relu')(uconv)

    return uconv


##### MODEL STRUCTURE #####

# Residual Attention UNet 2D Model
def res_atten_unet_2d_model(input_shape, num_classes):
    """
    Build a Residual Attention UNet 2D model for multi-class segmentation.

    Args:
        input_shape (tuple): shape including 3 dimensions:
            img_height (int): height of the input 2D image
            img_width (int): width of the input 2D image
            img_channels (int): number of input channels
        num_classes (int): number of segmentation classes
    Returns:
        model (keras Model): Residual Attention UNet 2D model including all layers
    """

    img_height, img_width, img_channels = input_shape
    input_layer = Input((img_height, img_width, img_channels))
    inputs = input_layer

    ### ENCODER ###

    # Block 1
    conv1, pool1 = downsampling_res_block(1, 16, None, inputs)

    # Block 2
    conv2, pool2 = downsampling_res_block(2, 32, 0.1, pool1)

    # Block 3
    conv3, pool3 = downsampling_res_block(3, 64, 0.2, pool2)

    # Block 4
    conv4, pool4 = downsampling_res_block(4, 128, 0.2, pool3)

    # Block 5 (bridge)
    conv5 = Conv2D(256, (3, 3), kernel_initializer=kernel_init, padding='same', name="enc_b5_conv1")(pool4)
    conv5 = BatchNormalization()(conv5)
    conv5 = Activation('relu')(conv5)
    conv5 = Dropout(0.25)(conv5)
    conv5 = Conv2D(256, (3, 3), kernel_initializer=kernel_init, padding='same', name="enc_b5_conv2")(conv5)
    conv5 = BatchNormalization()(conv5)
    # Residual Connection
    shortcut = Conv2D(256, (1, 1), kernel_initializer=kernel_init, padding='same', name=f"enc_b5_shortcut")(pool4)
    shortcut = BatchNormalization()(shortcut)
    conv5 = Add()([conv5, shortcut])
    conv5 = Activation('relu')(conv5)

    ### DECODER ###

    # Block 4
    uconv4 = upsampling_ag_res_block(4, 128, 0.2, conv5, conv4)

    # Block 3
    uconv3 = upsampling_ag_res_block(3, 64, 0.2, uconv4, conv3)

    # Block 2
    uconv2 = upsampling_ag_res_block(2, 32, 0.1, uconv3, conv2)

    # Block 1
    uconv1 = upsampling_ag_res_block(1, 16, 0.1, uconv2, conv1)

    outputs = Conv2D(num_classes, (1, 1), activation='softmax', name="dec_conv_softmax_output")(uconv1)

    model = Model(inputs=[input_layer], outputs=[outputs])

    return model