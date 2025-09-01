from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv3D, MaxPooling3D, concatenate, Conv3DTranspose, \
    BatchNormalization, Dropout, Activation

from model.swin_unet_3d_model import SwinTransformer3DBlock
from model.embedding import PatchEmbeddingAndPositionEncoding3D

kernel_init = 'he_uniform'

################################################################

def downsampling_block(block_n, filter_n, drop_fac, inputs):
    """
    Implements single downsampling (encoder) block in TransUNet 3D (from UNet 3D).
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


def upsampling_block(block_n, filter_n, drop_fac, inputs, skip_conn):
    """
    Implements single upsampling (decoder) block in TransUNet 3D (from UNet 3D).
    The block performs:
        1. Upsampling of the input feature map using transposed convolution.
        2. Concatenation of the upsampled features with the gated skip connection.
        3. Convolutional layers with Batch Normalization and ReLU activation.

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
    concat = concatenate([uconv, skip_conn])
    uconv = Conv3D(filter_n, (3, 3, 3), kernel_initializer=kernel_init, padding='same', name=f"dec_b{block_n}_conv1")(concat)
    uconv = BatchNormalization()(uconv)
    uconv = Activation('relu')(uconv)
    uconv = Dropout(drop_fac)(uconv)
    uconv = Conv3D(filter_n, (3, 3, 3), kernel_initializer=kernel_init, padding='same', name=f"dec_b{block_n}_conv2")(uconv)
    uconv = BatchNormalization()(uconv)
    uconv = Activation('relu')(uconv)

    return uconv


##### MODEL STRUCTURE #####

# TransUnet 3D Model
def trans_unet_3d_model(input_shape, num_classes):
    """
    Build an TransUNet 3D model for multi-class segmentation.

    Args:
        input_shape (tuple): Shape including 4 dimensions:
            depth (int): deep of the input 3D image (number of slices),
            height (int): height of the input 3D image,
            width (int): width of the input 3D image,
            channels (int): number of input channels.
        num_classes (int): Number of segmentation classes.
    Returns:
        model (keras Model): TransUNet 3D model including all layers.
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

    # Transformer Layers
    trans_input = pool3
    dim = 96
    x = PatchEmbeddingAndPositionEncoding3D(patch_size=1, embedding_dim=dim)(trans_input)
    for i in range(6):
        x = SwinTransformer3DBlock(dimension=dim, heads_num=8, window_size=8, mlp_ratio=4.0, dropout=0.25)(x)

    trans_output = Conv3D(64, kernel_size=(1, 1, 1), strides=1, padding='valid', name=f"enc_trans_conv")(x)

    ### DECODER ###

    # Block 3
    uconv3 = upsampling_block(3, 64, 0.2,trans_output, conv3)

    # Block 2
    uconv2 = upsampling_block(2, 32, 0.1, uconv3, conv2)

    # Block 1
    uconv1 = upsampling_block(1, 16, 0.1, uconv2, conv1)

    outputs = Conv3D(num_classes, (1, 1, 1), activation='softmax', name="dec_conv_softmax_output")(uconv1)

    model = Model(inputs=[input_layer], outputs=[outputs])

    return model