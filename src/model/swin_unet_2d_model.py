import tensorflow as tf
import numpy as np
from tensorflow.keras import layers
from model.embedding import PatchEmbeddingAndPositionEncoding2D


def split_to_windows(x, window_size, shifted):
    """
    Split an image tensor into non-overlapping square windows.
    This function reshapes an input image into a set of smaller windows.
    Optionally, the windows can be shifted by half the window size.

    Args:
        x (tf.Tensor): Input image tensor of shape (batch size, height, width, channels).
        window_size (int): Size of the square window (height = width).
        shifted (bool): If True, shifts the windows by window_size // 2.
    Returns:
        tf.Tensor: Tensor of shape (batch size * windows number, window_size^2, channels),
            where each row corresponds to a flattened window.
    """
    _, height, width, channels = tf.shape(x)[0], tf.shape(x)[1], tf.shape(x)[2], tf.shape(x)[3]
    window_num_y = height // window_size
    window_num_x = width // window_size
    if shifted:
        shift_size = window_size // 2
        x = tf.roll(x, shift=[-shift_size, -shift_size], axis=[1, 2])
    x = tf.reshape(x,(-1, window_num_y, window_size, window_num_x, window_size, channels))
    x = tf.transpose(x, perm=[0, 1, 3, 2, 4, 5]) # (batch_size, window_num_y, window_num_x, window_size, window_size, channels)
    x = tf.reshape(x, (-1, window_size, window_size, channels))
    x = tf.reshape(x, (-1, window_size * window_size, channels))
    return x


def reverse_windows_split(x, window_size, height, width, shifted):
    """
    Reconstruct the original image from its windowed representation.
    This function reverses the window splitting process performed by `split_to_windows`.
    Optionally, a window shift can be reversed.

    Args:
        x (tf.Tensor): Input tensor of windows, shape (batch size * windows number, window_size, window_size, channels).
        window_size (int): Size of the square window.
        height (int): Target image height.
        width (int): Target image width.
        shifted (bool): If True, applies the reverse of the window shift.
    Returns:
        x (tf.Tensor): Reconstructed image tensor of shape (batch_size, height, width, channels).
    """
    _, _, _, channels = tf.shape(x)[0], tf.shape(x)[1], tf.shape(x)[2], tf.shape(x)[3]
    window_num_y = height // window_size
    window_num_x = width // window_size
    x = tf.reshape(x,(-1, window_num_y, window_num_x, window_size, window_size, channels))
    x = tf.transpose(x, perm=[0, 1, 3, 2, 4, 5])
    x = tf.reshape(x,( -1, height, width, channels))
    if shifted:
        shift_size = window_size // 2
        x = tf.roll(x, shift=[shift_size, shift_size], axis=[1, 2])
    return x


# Multi-Head Self-Attention
class WindowMultiHeadAttention(layers.Layer):
    """
    Multi-Head Self-Attention applied on non-overlapping local windows.

    This layer computes attention scores within fixed-size windows
    and integrates relative positional encoding to preserve spatial structure.

    Args:
        dimension (int): Input feature dimension.
        window_size (int): Size of the square window.
        heads_num (int): Number of attention heads.
    """

    def __init__(self, dimension, window_size, heads_num):
        super().__init__()
        self.window_size = window_size
        self.heads_num = heads_num
        self.scale = 1 / tf.math.sqrt(tf.cast(dimension // heads_num, dtype=tf.float32))
        self.create_qkv = tf.keras.layers.Dense(dimension * 3, use_bias=False)
        self.linear_layer = layers.Dense(dimension)
        self.relative_position_bias_table = None
        self.relative_position_index = None

    def _create_relative_position_bias(self):
        """
        Create a trainable table for relative position bias.

        Returns:
            tf.Variable: Relative position bias table of shape
            ((2 * window_size - 1) ** 2, heads_num).
        """

        return self.add_weight(
            shape=((2 * self.window_size - 1) ** 2, self.heads_num),
            initializer=tf.zeros_initializer(),
            dtype=tf.float32,
            trainable=True,
        )

    def _create_relative_position_index(self):
        """
        Create a fixed index tensor mapping positions to relative coordinates.

        Returns:
            tf.Tensor: Flattened tensor encoding relative position indices of shape (window_size ** 4,).
        """

        # Create matrix of window coordinations
        coords_h = np.arange(self.window_size)
        coords_w = np.arange(self.window_size)
        coords_matrix = np.meshgrid(coords_h, coords_w, indexing="ij")  # shape: 2 x (window_size, window_size)
        coords = np.stack(coords_matrix)  # shape: (2, window_size, window_size)

        # Substract coordination to receive shift vectors
        relative_coords_h = coords[0, :, :, None, None] - coords[0, None, None, :, :]  # shape:(window_s, window_s, window_s, window_s)
        relative_coords_w = coords[1, :, :, None, None] - coords[1, None, None, :, :]  # shape:(window_s, window_s, window_s, window_s)
        relative_coords = np.stack([relative_coords_h, relative_coords_w], axis=-1)  # shape:(window_s, window_s, window_s, window_s, 2)
        relative_coords = relative_coords.reshape(self.window_size * self.window_size,
                                                  self.window_size * self.window_size, 2)  # shape:(window_s x window_s, window_s x window_s, 2)
        # Unique values: [-7 -6 -5 -4 -3 -2 -1  0  1  2  3  4  5  6  7]

        # Shift values to positive range [0, 2 * window_size-1]
        relative_coords[:, :, 0] += self.window_size - 1
        relative_coords[:, :, 1] += self.window_size - 1
        # Unique values: [ 0  1  2  3  4  5  6  7  8  9 10 11 12 13 14]

        # Multiply row values to range[0, 2 * (window_size-1) * (2 * window_size - 1)]
        relative_coords[:, :, 0] *= 2 * self.window_size - 1
        # Unique values: [  0  15  30  45  60  75  90 105 120 135 150 165 180 195 210]

        # Sum values of single shift vector to one value
        relative_position_index = relative_coords.sum(-1)  # shape: (64, 64)
        # Unique values: [  0   1   2 ... 222 223 224] # 255 values

        # Make tensor with non-learnable values
        relative_position_index = tf.Variable(
            initial_value=relative_position_index,
            shape=relative_position_index.shape,
            dtype=tf.int32,
            trainable=False,
        )

        return tf.reshape(relative_position_index, (-1,)) # shape: (window_size ** 4)

    def build(self, input_shape):
        """
        Build the relative position bias and index tables.

        Args:
            input_shape (tuple): Shape of the input tensor.
        """
        self.relative_position_bias_table = self._create_relative_position_bias()
        self.relative_position_index = self._create_relative_position_index()

    def call(self, x, attn_mask):
        """
        Apply window-based multi-head self-attention.

        Args:
            x (tf.Tensor): Input tensor of shape (batch_size * num_windows, window_size^2, channels).
            attn_mask (tf.Tensor, optional): Attention mask for shifted windows, shape (window_size^2, window_size^2).
                Defaults to None.
        Returns:
            tf.Tensor: Output tensor of shape (batch_size * num_windows, window_size^2, channels).
        """
        _, size, channels = tf.shape(x)[0], tf.shape(x)[1], tf.shape(x)[2]

        qkv = self.create_qkv(x)
        head_dim = channels // self.heads_num
        qkv = tf.reshape(qkv, (-1, size, 3, self.heads_num, head_dim)) # shape: (batch_size, size, 3, heads_num, head_dim) e.g. (256, 64, 3, 4, 24)
        qkv = tf.transpose(qkv, (2, 0, 3, 1, 4)) # shape: (3, batch_size, heads_num, size, head_dim) e.g. (3, 256, 4, 64, 24)
        q, k, v = qkv[0], qkv[1], qkv[2] # q, k, v = (batch_size, heads_num, size, head_dim) e.g. (256, 4, 64, 24)
        k = tf.transpose(k, (0, 1, 3, 2)) # k = (batch_size, heads_num, head_dim, size) e.g. (256, 4, 24, 64)

        # Calculate raw Attention
        attention = tf.matmul(q, k)
        attention *= self.scale # attention = (batch_size, heads_num, size, head_dim) (256, 4, 64, 64)

        # Add relative position bias to "attention"
        relative_position_bias = tf.gather(self.relative_position_bias_table, self.relative_position_index, axis=0)
        relative_position_bias = tf.reshape(relative_position_bias, (self.window_size ** 2, self.window_size ** 2, -1))
        relative_position_bias = tf.transpose(relative_position_bias, [2, 0, 1]) #shape: (heads_num, window_size ** 2, window_size ** 2)
        attention = attention + tf.expand_dims(relative_position_bias, 0) #shape: (1, heads_num, window_size ** 2, window_size ** 2)
        # attention shape: (batch_size, heads_num, window_size ** 2, window_size ** 2)

        # Apply attention mask
        if attn_mask is not None:
            mask_size = tf.shape(attn_mask)[0]
            mask_reshaped = tf.cast(tf.expand_dims(tf.expand_dims(attn_mask, axis=1), axis=0), "float32")
            attention = tf.reshape(attention, (-1, mask_size, self.heads_num, size, size)) + mask_reshaped
            attention = tf.reshape(attention, (-1, self.heads_num, size, size))

        attention = tf.nn.softmax(attention, axis=-1)

        # Apply Attention
        x = tf.matmul(attention, v)
        x = tf.transpose(x, (0, 2, 1, 3))
        x = tf.reshape(x, (-1, size, channels))
        x = self.linear_layer(x)

        return x


# Swin Transformer block
class SwinTransformerBlock(layers.Layer):
    """
    Swin Transformer block with Window-based Multi-Head Self-Attention (W-MSA)
    and Shifted Window Multi-Head Self-Attention (SW-MSA).
    The block also includes residual connections, layer normalization, and MLPs.

    Args:
        dimension (int): Embedding dimension.
        heads_num (int): Number of attention heads.
        window_size (int): Size of the square window.
        mlp_ratio (float, optional): Expansion ratio for MLP hidden layer. Default is 2.0.
        dropout (float, optional): Dropout rate. Default is 0.1.
    """

    def __init__(self, dimension, heads_num, window_size, mlp_ratio=2.0, dropout=0.1):
        super().__init__()
        self.dimension = dimension
        self.window_size = window_size
        self.shift_size = window_size // 2
        self.norm_layer1 = layers.LayerNormalization(axis=-1, epsilon=1e-4)
        self.norm_layer2 = layers.LayerNormalization(axis=-1, epsilon=1e-4)
        self.norm_layer3 = layers.LayerNormalization(axis=-1, epsilon=1e-4)
        self.norm_layer4 = layers.LayerNormalization(axis=-1, epsilon=1e-4)
        self.attn_mask = None
        self.w_msa1 = WindowMultiHeadAttention(dimension=dimension, window_size=self.window_size, heads_num=heads_num)
        self.w_msa2 = WindowMultiHeadAttention(dimension=dimension, window_size=self.window_size, heads_num=heads_num)
        self.dropout_layer = layers.Dropout(dropout)
        self.mlp1 = tf.keras.Sequential([layers.Dense(units=dimension * mlp_ratio, activation='gelu'),
                                         layers.Dropout(dropout), layers.Dense(dimension), layers.Dropout(dropout)])
        self.mlp2 = tf.keras.Sequential([layers.Dense(units=dimension * mlp_ratio, activation='gelu'),
                                         layers.Dropout(dropout), layers.Dense(dimension), layers.Dropout(dropout)])

    def build(self, input_shape):
        """
        Build the attention mask used for shifted windows.

        Args:
            input_shape (tuple): Shape of the input tensor: (batch_size, height, width, channels).
        """

        _, height, width, _ = input_shape

        h_slices = (
            slice(0, -self.window_size),
            slice(-self.window_size, -self.shift_size),
            slice(-self.shift_size, None),
        )
        w_slices = (
            slice(0, -self.window_size),
            slice(-self.window_size, -self.shift_size),
            slice(-self.shift_size, None),
        )

        # Calculate areas values
        mask_array = np.zeros((1, height, width, 1))
        idx= 0
        for h in h_slices:
            for w in w_slices:
                mask_array[:, h, w, :] = idx
                idx += 1
        mask_array = tf.convert_to_tensor(mask_array)

        # Split mask to windows
        mask_windows = split_to_windows(mask_array, self.window_size, shifted=False)

        # Compare values (areas) using subtraction
        mask_windows = tf.reshape(mask_windows, [-1, self.window_size * self.window_size])
        attn_mask = tf.expand_dims(mask_windows, axis=1) - tf.expand_dims(mask_windows, axis=2)
        # Mask attention between patches in the same area is 0 (no change attention)
        # Mask attention between patches from different areas has relatively small value -100 (decrease attention)
        attn_mask = np.where(attn_mask != 0, -100.0, attn_mask)
        attn_mask = np.where(attn_mask == 0, 0.0, attn_mask)

        self.attn_mask = tf.Variable(
            initial_value=attn_mask,
            shape=attn_mask.shape,
            dtype=attn_mask.dtype,
            trainable=False,
        ) #shape: (window_size ** 2, window_size ** 2, window_size ** 2) e.g. (64, 64, 64)

    def call(self, x, *args, **kwargs):
        """
        Forward pass through the Swin Transformer block.

        Args:
            x (tf.Tensor): Input tensor of shape (batch_size, height, width, channels).
        Returns:
            tf.Tensor: Output tensor of the same shape as input.
        """

        _, h_patches, w_patches, channels = tf.shape(x)[0], tf.shape(x)[1], tf.shape(x)[2], tf.shape(x)[3]

        x_shortcut = tf.reshape(x, (-1, h_patches * w_patches, channels)) # (4, 64 * 64, 96)

        # Layer Normalization
        x = self.norm_layer1(x)

        # Split to windows
        x = split_to_windows(x, self.window_size, shifted=False)  # (256, 8, 8, 96)

        # W-MSA
        x = self.w_msa1(x, attn_mask=None)  # (256, 64, 96)

        # Reverse windows
        x = tf.reshape(x, (-1, self.window_size, self.window_size, channels)) #(256, 8, 8, 96)
        x = reverse_windows_split(x, self.window_size, h_patches, w_patches, shifted=False)
        x = tf.reshape(x, (-1, h_patches * w_patches, channels)) #(4, 4096, 96)

        # Dropout
        x = self.dropout_layer(x)

        # Residual connection
        x = layers.Add()([x_shortcut, x]) #(4, 4096, 96)
        x_shortcut = x

        # Layer Normalization
        x = self.norm_layer2(x)

        # MLP
        x = self.mlp1(x)  # (4, 4096, 96)

        # Residual connection
        x = layers.Add()([x_shortcut, x]) #(4, 4096, 96)
        x_shortcut = x #(4, 4096, 96)

        # Layer Normalization
        x = self.norm_layer3(x)

        # Split to windows
        x = tf.reshape(x, (-1, h_patches, w_patches, channels))  # (4, 64, 64, 96)
        x = split_to_windows(x, self.window_size, shifted=True)

        # Shifted W-MSA
        x = self.w_msa2(x, attn_mask=self.attn_mask)  # (256, 64, 96)

        # Reverse windows
        x = tf.reshape(x, (-1, self.window_size, self.window_size, channels))
        x = reverse_windows_split(x, self.window_size, h_patches, w_patches, shifted=True)
        x = tf.reshape(x, (-1, h_patches * w_patches, channels))

        # Dropout
        x = self.dropout_layer(x)

        # Residual connection
        x = layers.Add()([x_shortcut, x])
        x_shortcut = x

        # Layer Normalization
        x = self.norm_layer4(x)

        # MLP
        x = self.mlp2(x)  # (4, 4096, 96)

        # Residual connection
        x = layers.Add()([x_shortcut, x])

        x = tf.reshape(x, (-1, h_patches, w_patches, channels))
        return x


# Patch Merging
class PatchMerging(layers.Layer):
    """
    Patch Merging layer for Swin-UNet encoder. Reduces the spatial resolution by a factor of 2 in height and width
    by merging 2x2 patches and applying a linear projection.
    """

    def __init__(self, embedding_dim):
        super().__init__()
        self.dimension = embedding_dim
        self.norm_layer = layers.LayerNormalization(axis=-1, epsilon=1e-4)
        self.linear_layer = tf.keras.layers.Dense(units=embedding_dim, use_bias=False)


    def call(self, x, *args, **kwargs):
        """
        Merge neighboring 2x2 patches.

        Args:
            x (tf.Tensor): Input tensor of shape (batch_size, patches_h, patches_w, channels).
        Returns:
            tf.Tensor: Output tensor of shape (batch_size, patches_h/2, patches_w/2, channels).
        """

        # Perform patch merging
        x0 = x[:, 0::2, 0::2, :]  # top-left
        x1 = x[:, 1::2, 0::2, :]  # top-right
        x2 = x[:, 0::2, 1::2, :]  # bottom-left
        x3 = x[:, 1::2, 1::2, :]  # bottom-right
        # Concatenate along the channel dimension
        x = tf.concat([x0, x1, x2, x3], axis=-1)

        # Apply layer normalization
        x = self.norm_layer(x)
        # Apply linear reduction
        x = self.linear_layer(x)

        return x


# Encoder Stage block
def encoder_stage(layer_num, dimension, heads_num, window_size, x, mlp_ratio=2.0, dropout=0.1, patch_embedding=False):
    patch_layer = None
    if patch_embedding:
        patch_layer = PatchEmbeddingAndPositionEncoding2D(patch_size=2, embedding_dim=dimension)
    else:
        patch_layer = PatchMerging(embedding_dim=dimension)

    x = patch_layer(x)
    for i in range(layer_num):
        x = SwinTransformerBlock(dimension=dimension,
                                 heads_num=heads_num,
                                 window_size=window_size,
                                 mlp_ratio=mlp_ratio,
                                 dropout=dropout
                                 )(x)
    return x


# Patch Expanding
class PatchExpanding(layers.Layer):
    """
    Patch Expanding layer for Swin Transformer decoders.
    Increases the spatial resolution by expanding patches and reducing channel dimension accordingly.

    Args:
        embedding_dim (int): Input embedding dimension.
        expand_factor (int): Factor to expand height and width.
    """

    def __init__(self, embedding_dim, expand_factor):
        super().__init__()
        self.dimension = embedding_dim
        self.expand_factor = expand_factor
        self.hidden_dim= 4 * embedding_dim
        self.linear_layer = layers.Dense(units=self.hidden_dim, use_bias=False)

    def call(self, x, *args, **kwargs):
        """
        Expand patches spatially by the expand factor.

        Args:
            x (tf.Tensor): Input tensor of shape (batch_size, patches_h, patches_w, channels).
        Returns:
            tf.Tensor: Output tensor of shape (batch_size, patches_h * expand_factor, patches_w * expand_factor,
                 channels / expand_factor^2).
        """

        x = self.linear_layer(x)
        batch_size, h_patches, w_patches, channels = tf.shape(x)[0], tf.shape(x)[1], tf.shape(x)[2], tf.shape(x)[3]
        ex_fa = self.expand_factor
        x = tf.reshape(x, (-1, h_patches, ex_fa, w_patches, ex_fa, channels // (ex_fa ** 2)))
        x = tf.transpose(x, [0, 1, 3, 2, 4, 5])
        x = tf.reshape(x, (-1, h_patches * ex_fa, w_patches * ex_fa, channels // (ex_fa ** 2)))

        return x


# Decoder Stage block
def decoder_stage(layer_num, dimension, heads_num, window_size, x, skip_conn, mlp_ratio=2.0, dropout=0.1):
    """
    Decoder stage with patch expanding, skip connections, and Swin Transformer blocks.

    Args:
        layer_num (int): Number of SwinTransformerBlocks in this stage.
        dimension (int): Embedding dimension for this stage.
        heads_num (int): Number of attention heads.
        window_size (int): Window size used in attention.
        x (tf.Tensor): Input tensor from previous layer.
        skip_conn (tf.Tensor): Skip connection tensor from the encoder.
        mlp_ratio (float, optional): MLP expansion ratio.
        dropout (float, optional): Dropout rate.
    Returns:
        tf.Tensor: Output tensor of shape (batch_size, h', w', channels').
    """

    patch_expanding_layer = PatchExpanding(embedding_dim=dimension, expand_factor=2)
    back_dim_layer = layers.Dense(dimension)

    x = patch_expanding_layer(x)
    x = tf.concat([x, skip_conn], axis=-1)
    x = back_dim_layer(x)
    for i in range(layer_num):
        x = SwinTransformerBlock(
            dimension=dimension,
            heads_num=heads_num,
            window_size=window_size,
            mlp_ratio=mlp_ratio,
            dropout=dropout
        )(x)

    return x


##### MODEL STRUCTURE #####

# Swin-UNet 2D Model
def swin_unet_2d_model(input_shape, num_classes):
    """
    Build the Swin-UNet 2D model for semantic segmentation.

    This model follows an encoder-decoder structure with Swin Transformer
    blocks in both paths, skip connections, and patch merging/expanding layers.

    Args:
        input_shape (tuple): Input image shape as (height, width, channels).
        num_classes (int): Number of output segmentation classes.
    Returns:
        tf.keras.Model: A Keras Model instance implementing Swin-UNet.
    """

    img_height, img_width, img_channels = input_shape
    inputs = tf.keras.Input((img_height, img_width, img_channels))
    channels = 96 #96, 192, 384, 768

    # Encoder
    x1 = encoder_stage(layer_num=2, dimension=channels, heads_num=8, window_size=8, x=inputs,
                       mlp_ratio=4.0, dropout=0.0, patch_embedding=True)
    # x1 = (B, H/2, W/2, C)
    x2 = encoder_stage(layer_num=2, dimension=2*channels, heads_num=8, window_size=8, x=x1,
                       mlp_ratio=4.0, dropout=0.1)
    # x2 = (B, H/4, W/4, 2C)
    x3 = encoder_stage(layer_num=2, dimension=4 * channels, heads_num=4, window_size=8, x=x2,
                       mlp_ratio=2.0, dropout=0.2)
    # x3 = (B, H/8, W/8, 4C)

    # Bottleneck
    x4 = encoder_stage(layer_num=2, dimension=8 * channels, heads_num=4, window_size=8, x=x3,
                       mlp_ratio=2.0, dropout=0.2)
    # x4 = (B, H/16, W/16, 8C)

    # Decoder
    x3_d = decoder_stage(layer_num=2, dimension=4 * channels, heads_num=4, window_size=8, x=x4, skip_conn=x3,
                         mlp_ratio=2.0, dropout=0.2)
    # x3_d = (B, H/8, W/8, 4C)
    x2_d = decoder_stage(layer_num=2, dimension=2 * channels, heads_num=8, window_size=8, x=x3_d, skip_conn=x2,
                         mlp_ratio=4.0, dropout=0.1)
    # x2_d = (B, H/4, W/4, 2C)
    x1_d = decoder_stage(layer_num=2, dimension=channels, heads_num=8, window_size=8, x=x2_d, skip_conn=x1,
                         mlp_ratio=4.0, dropout=0.0)
    # x1_d = (B, H/2, W/2, C)
    x_expand = PatchExpanding(embedding_dim=channels, expand_factor=2)(x1_d)
    # x_expand = (B, H, W, 2)

    outputs = layers.Conv2D(num_classes, kernel_size=(1, 1), activation='softmax')(x_expand)

    return tf.keras.Model([inputs], [outputs])
