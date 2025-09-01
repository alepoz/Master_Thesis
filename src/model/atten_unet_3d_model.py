import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv3D, MaxPooling3D, concatenate, Conv3DTranspose, \
    BatchNormalization, Dropout, Add, Multiply, Activation

kernel_init = 'he_uniform'

################################################################

def attention_gate(gate_signal, skip_conn, filters_n):
    """
    Implements Attention Gate calculation for 3D model.
    The block performs:
        1. Convolutional layer with Batch Normalization applied on gate signal and skip connection.
        2. Summation of two signals with applied ReLU activation.
        3. Convolutional layers with Batch Normalization and ReLU activation.
        4. Multiplication of input skip connection and transformed signals.

    Args:
        gate_signal (tf.Tensor): Gate signal from deeper layer, shape: (x, x, x, y).
        skip_conn (tf.Tensor): Signal from skip connection, shape: (x, x, x, y).
        filters_n (int): Number of filters applied in convolution, number: y.
    Returns:
        attention_output (tf.Tensor): Output of Attention Gate, shape: (x, x, x, y).
    """

    g_conv = Conv3D(filters_n, kernel_size=(1, 1, 1), padding='same', name=f"ag_g_conv_{filters_n}f")(gate_signal)
    g_conv = BatchNormalization()(g_conv)
    x_conv = Conv3D(filters_n, kernel_size=(1, 1, 1), padding='same', name=f"ag_x_conv_{filters_n}f")(skip_conn)
    x_conv = BatchNormalization()(x_conv)
    added_xg = Add()([g_conv, x_conv])
    activ_relu_xg = Activation('relu')(added_xg)
    psi_xg = Conv3D(filters=1, kernel_size=(1, 1, 1), padding='same', name=f"ag_psi_conv_{filters_n}f")(activ_relu_xg)
    psi_xg = BatchNormalization()(psi_xg)
    activ_sigmoid_xg = Activation('sigmoid')(psi_xg)
    # activ_sigmoid_x shape: (x, x, x, 1)
    attention_output = Multiply()([skip_conn, activ_sigmoid_xg])
    # attention_output shape: (x, x, x, y)

    return attention_output


def downsampling_block(block_n, filter_n, drop_fac, inputs):
    """
    Implements single downsampling (encoder) block in Attention UNet 3D.
    The block performs:
        1. Convolutional layers with Batch Normalization and ReLU activation.
        2. Downsampling of the input feature map using max-pooling layer.

    Args:
        block_n (int): Block's index, used for unique layer naming.
        filter_n (int): Number of filters applied in convolutional layer.
        drop_fac (float): Dropout rate in range [0, 1]. If None, dropout is disabled.
        inputs (tf.Tensor): Input tensor to the block.
    Returns:
        conv (tf.Tensor): Output of convolution layer (used in skip connection).
        pool (tf.Tensor): Output of max pooling layer forwarded to deeper layer.
    """

    conv = Conv3D(filter_n, (3, 3, 3), kernel_initializer=kernel_init, padding='same', name=f"enc_b{block_n}_conv1")(inputs)
    conv = BatchNormalization()(conv)
    conv = Activation('relu')(conv)
    if drop_fac:
        conv = Dropout(drop_fac)(conv)
    conv = Conv3D(filter_n, (3, 3, 3), kernel_initializer=kernel_init, padding='same', name=f"enc_b{block_n}_conv2")(conv)
    conv = BatchNormalization()(conv)
    conv = Activation('relu')(conv)
    pool = MaxPooling3D(pool_size=(2, 2, 2), name=f"enc_b{block_n}_maxpool")(conv)

    return conv, pool


def upsampling_ag_block(block_n, filter_n, drop_fac, inputs, skip_conn):
    """
    Implements single upsampling (decoder) block in Attention UNet 3D.
    The block performs:
        1. Upsampling of the input feature map using transposed convolution.
        2. Application of an attention gate to the corresponding skip connection.
        3. Concatenation of the upsampled features with the gated skip connection.
        4. Convolutional layers with Batch Normalization and ReLU activation.

    Args:
        block_n (int): Block's index, used for unique layer naming.
        filter_n (int): Number of filters applied in convolutional layer.
        drop_fac (float): Dropout rate in range [0, 1]. If None, dropout is disabled.
        inputs (tf.Tensor): Input tensor to the block.
        skip_conn (tf.Tensor): Skip connection signal from the corresponding encoder block.
    Returns:
        uconv (tf.Tensor): Output of convolution layer forwarded to shallower layer.
    """

    uconv = Conv3DTranspose(filter_n, (2, 2, 2), strides=(2, 2, 2), padding='same', name=f"dec_b{block_n}_convTrans")(inputs)
    attn = attention_gate(uconv, skip_conn, filters_n=filter_n)
    concat = concatenate([uconv, attn])
    uconv = Conv3D(filter_n, (3, 3, 3), kernel_initializer=kernel_init, padding='same', name=f"dec_b{block_n}_conv1")(concat)
    uconv = BatchNormalization()(uconv)
    uconv = Activation('relu')(uconv)
    uconv = Dropout(drop_fac)(uconv)
    uconv = Conv3D(filter_n, (3, 3, 3), kernel_initializer=kernel_init, padding='same', name=f"dec_b{block_n}_conv2")(uconv)
    uconv = BatchNormalization()(uconv)
    uconv = Activation('relu')(uconv)

    return uconv


##### MODEL STRUCTURE #####

# Attention UNet 3D Model
def attention_unet_3d_model(input_shape, num_classes):
    """
    Build an Attention UNet 3D model for multi-class segmentation.

    Args:
        input_shape (tuple): shape including 4 dimensions:
            depth (int): deep of the input 3D image (number of slices),
            height (int): height of the 3D input image,
            width (int): width of the 3D input image,
            channels (int): number of input channels.
        num_classes (int): Number of segmentation classes.
    Returns:
        model (keras.Model): Attention UNet 3D model including all layers.
    """

    img_deep, img_height, img_width, img_channels = input_shape
    input_layer = Input((img_deep, img_height, img_width, img_channels))
    inputs = input_layer

    ### ENCODER ###

    # Block 1
    conv1, pool1 = downsampling_block(1, 16, None, inputs)

    # Block 2
    conv2, pool2 = downsampling_block(2, 32, 0.1, pool1)

    # Block 3
    conv3, pool3 = downsampling_block(3, 64, 0.2, pool2)

    # Block 4
    conv4, pool4 = downsampling_block(4, 128, 0.25, pool3)

    # Block 5 (bridge)
    conv5 = Conv3D(256, (3, 3, 3), kernel_initializer=kernel_init, padding='same', name="enc_b5_conv1")(pool4)
    conv5 = BatchNormalization()(conv5)
    conv5 = Activation('relu')(conv5)
    conv5 = Dropout(0.25)(conv5)
    conv5 = Conv3D(256, (3, 3, 3), kernel_initializer=kernel_init, padding='same', name="enc_b5_conv2")(conv5)
    conv5 = BatchNormalization()(conv5)
    conv5 = Activation('relu')(conv5)

    ### DECODER ###

    # Block 4
    uconv4 = upsampling_ag_block(4, 128, 0.25, conv5, conv4)

    # Block 3
    uconv3 = upsampling_ag_block(3, 64, 0.2, uconv4, conv3)

    # Block 2
    uconv2 = upsampling_ag_block(2, 32, 0.1, uconv3, conv2)

    # Block 1
    uconv1 = upsampling_ag_block(1, 16, 0.1, uconv2, conv1)

    outputs = Conv3D(num_classes, (1, 1, 1), activation='softmax', name="dec_conv_softmax_output")(uconv1)

    model = Model(inputs=[input_layer], outputs=[outputs])

    return model
