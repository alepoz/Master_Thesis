import tensorflow as tf
import numpy as np
from tensorflow.keras import layers
from model.embedding import PatchEmbeddingAndPositionEncoding3D


def split_to_3d_windows(x, window_size, shifted):
    """
    Split a 5D tensor into non-overlapping cubic windows.
    Reshapes an input volume (D×H×W) into a batch of smaller windows of size `window_size` along each spatial axis.
    Optionally applies a cyclic shift by 'window_size // 2' voxels before partitioning (used by SW-MSA).

    Args:
        x (tf.Tensor): Input volume of shape (batch_size, depth, height, width, channels).
        window_size (int): Edge length of a cubic window (depth = height = width).
        shifted (bool): If True, apply a negative cyclic shift of `window_size // 2` along (D, H, W) before splitting.
    Returns:
        tf.Tensor: Window tensor of shape (batch_size * num_windows, window_size**3, channels),
            where each row corresponds to a flattened cubic window.
    Notes:
        • Assumes depth, height and width are divisible by `window_size`.
        • `num_windows = (depth / window_size) * (height / window_size) * (width / window_size)`.
    """

    _, depth, height, width, channels = tf.shape(x)[0], tf.shape(x)[1], tf.shape(x)[2], tf.shape(x)[3], tf.shape(x)[4]
    window_num_y = height // window_size
    window_num_x = width // window_size
    window_num_z = depth // window_size
    if shifted:
        shift_size = window_size // 2
        x = tf.roll(x, shift=[-shift_size, -shift_size, -shift_size], axis=[1, 2, 3])
    x = tf.reshape(x,(-1, window_num_z, window_size, window_num_y, window_size, window_num_x, window_size, channels))
    x = tf.transpose(x, perm=[0, 1, 3, 5, 2, 4, 6, 7])
    # (batch_size, window_num_z, window_num_y, window_num_x, window_size, window_size, window_size, channels)
    x = tf.reshape(x, (-1, window_size, window_size, window_size, channels))
    x = tf.reshape(x, (-1, window_size * window_size * window_size, channels))
    return x


def reverse_3d_windows_split(x, window_size, height, width, depth, shifted):
    """
    Reconstruct a 5D tensor from its cubic-window representation.
    Inverts the transformation performed by `split_to_3d_windows`.
    Optionally applies the reverse cyclic shift when `shifted=True`.

    Args:
       x (tf.Tensor): Window tensor of shape
           (batch_size * num_windows, window_size, window_size, window_size, channels)
           or (batch_size * num_windows, window_size**3, channels) after a prior reshape.
       window_size (int): Edge length of a cubic window (depth = height = width).
       height (int): Target output height.
       width (int): Target output width.
       depth (int): Target output depth.
       shifted (bool): If True, apply the inverse cyclic shift of `window_size // 2` along (D, H, W) after merging.
    Returns:
       tf.Tensor: Reconstructed volume of shape (batch_size, depth, height, width, channels).
    Notes:
       • Assumes depth, height and width are divisible by `window_size`.
    """

    channels = tf.shape(x)[-1]
    window_num_y = height // window_size
    window_num_x = width // window_size
    window_num_z = depth // window_size
    x = tf.reshape(x,(-1, window_num_z, window_num_y, window_num_x, window_size, window_size, window_size, channels))
    x = tf.transpose(x, perm=[0, 1, 4, 2, 5, 3, 6, 7])
    x = tf.reshape(x,( -1, depth, height, width, channels))
    if shifted:
        shift_size = window_size // 2
        x = tf.roll(x, shift=[shift_size, shift_size, shift_size], axis=[1, 2, 3])
    return x


# 3D Multi-Head Self-Attention
class WindowMultiHeadAttention3D(layers.Layer):
    """
    Window-based Multi-Head Self-Attention (3D).
    Computes self-attention inside non-overlapping 3D windows (cubes) and adds
    learnable relative positional bias specific to each head.

    Args:
        dimension (int): Input feature dimension (channels).
        window_size (int): Edge length of each cubic window.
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
        Create a trainable table of relative positional biases for 3D windows.

        Returns:
            tf.Variable: Tensor of shape ((2 * window_size - 1) ** 3, heads_num) containing per-head biases.
        """
        return self.add_weight(
            shape=((2 * self.window_size - 1) ** 3, self.heads_num),
            initializer=tf.zeros_initializer(),
            dtype=tf.float32,
            trainable=True,
        )

    def _create_relative_position_index(self):
        """
        Build a flattened index that maps pairwise voxel offsets to bias rows.

        Returns:
            tf.Tensor: 1D tensor of shape (window_size ** 6,) containing indices
                into `relative_position_bias_table` for every (query, key) pair inside a cubic window.
        Notes:
            • The index encodes relative offsets in (D, H, W) with a unique integer.
        """

        # Create matrix of window coordinations
        coords_matrix = np.meshgrid(
            np.arange(self.window_size),
            np.arange(self.window_size),
            np.arange(self.window_size),
            indexing="ij")  # output: 3 x (window_size, window_size, window_size)
        coords = np.stack(coords_matrix)  # shape: (3, window_size, window_size, window_size)

        # Substract coordination to receive shift vectors
        relative_coords_d = coords[0, :, :, :, None, None, None] - coords[0, None, None, None, :, :, :]
        relative_coords_h = coords[1, :, :, :, None, None, None] - coords[1, None, None, None, :, :, :]
        relative_coords_w = coords[2, :, :, :, None, None, None] - coords[2, None, None, None, :, :, :]
        relative_coords = np.stack([relative_coords_h, relative_coords_w, relative_coords_d], axis=-1)
        # shape:(window_s, window_s, window_s, window_s, window_s, window_s, 3)
        relative_coords = relative_coords.reshape(self.window_size ** 2, self.window_size ** 2, self.window_size ** 2, 3)
        # relative_coords shape = (64, 64, 64, 3) (window_s^2, window_s^2, window_s^2, 3)
        # Unique values: [-7 -6 -5 -4 -3 -2 -1  0  1  2  3  4  5  6  7]

        # Shift values to positive range [0, 2 * window_size-1]
        relative_coords += self.window_size - 1
        # Unique values: [ 0  1  2  3  4  5  6  7  8  9 10 11 12 13 14]

        # Multiply depth values to range[0, (2 * window_size - 1) * (2 * window_size - 1)]
        relative_coords[:, :, :, 2] *= (2 * self.window_size - 1) ** 2
        # Unique values: [ 0  225  450  675  900 1125 1350 1575 1800 2025 2250 2475 2700 2925 3150]
        # Multiply width values to range[0, (2 * window_size - 1)]
        relative_coords[:, :, :, 1] *= 2 * self.window_size - 1
        # Unique values: [  0  15  30  45  60  75  90 105 120 135 150 165 180 195 210]

        # Sum values of single shift vector to one value
        relative_position_index = relative_coords.sum(-1)  # shape: (64, 64, 64)
        # Unique values: [ 0  1  2  3  4 ... 3370 3371 3372 3373 3374]

        # Make tensor with non-learnable values
        relative_position_index = tf.Variable(
            initial_value=relative_position_index,
            shape=relative_position_index.shape,
            dtype=tf.int32,
            trainable=False,
        )

        return tf.reshape(relative_position_index, (-1,))  # shape: (window_size ** 6)

    def build(self, input_shape):
        """
        Create relative position buffers.

        Args:
            input_shape (tuple): Expected input shape (batch_size * num_windows, window_size**3, channels).
        """
        self.relative_position_bias_table = self._create_relative_position_bias()
        self.relative_position_index = self._create_relative_position_index()

    def call(self, x, attn_mask):
        """
        Apply 3D window self-attention with optional attention masking.

        Args:
            x (tf.Tensor): Input tensor of shape (batch_size * num_windows, S, channels) where S = window_size**3.
            attn_mask (tf.Tensor or None): Optional mask of shape (num_windows, S, S) or broadcastable equivalent.
            Used to suppress attention across shifted window boundaries (SW-MSA).
        Returns:
            tf.Tensor: Tensor of shape (batch_size * num_windows, S, channels) after attention + output projection.
        """

        # Calculate Attention
        _, size, channels = tf.shape(x)[0], tf.shape(x)[1], tf.shape(x)[2] # shape: (batch_size * 8^3, 8^3, 96)
        qkv = self.create_qkv(x) #e.g. shape: (batch_size * 8^3, 8^3, 3 * 96)
        head_dim = channels // self.heads_num
        qkv = tf.reshape(qkv, (-1, size, 3, self.heads_num, head_dim)) # e.g. shape: (bs * 8^3, 8^3, 3, 4, 24)
        qkv = tf.transpose(qkv, (2, 0, 3, 1, 4)) # e.g. shape: (3, bs * 8^3, 4, 8^3, 24)
        q, k, v = qkv[0], qkv[1], qkv[2] # e.g. shape: q, k, v = (bs * 8^3, 4, 8^3, 24)
        k = tf.transpose(k, (0, 1, 3, 2)) # e.g. k.shape: = (bs * 8^3, 4, 24, 8^3)
        attention = tf.matmul(q, k)
        attention *= self.scale # e.g. shape: (bs * 8^3, 4, 8^3, 8^3)

        # Add relative position bias to "attention"
        relative_position_bias = tf.gather(self.relative_position_bias_table, self.relative_position_index, axis=0)
        relative_position_bias = tf.reshape(relative_position_bias, (self.window_size ** 3, self.window_size ** 3, -1))
        relative_position_bias = tf.transpose(relative_position_bias, [2, 0, 1]) #shape: (heads_num, window_size ** 3, window_size ** 3)
        attention = attention + tf.expand_dims(relative_position_bias, 0) # shape: (1, heads_num, window_size ** 3, window_size ** 3)
        # e.g. attention shape: (batch_size * 8^3, 4, 8^3, * 8^3)

        # Apply attention mask
        if attn_mask is not None:
            mask_size = tf.shape(attn_mask)[0]
            mask_reshaped = tf.cast(tf.expand_dims(tf.expand_dims(attn_mask, axis=1), axis=0), "float32")
            attention = tf.reshape(attention, (-1, mask_size, self.heads_num, size, size)) + mask_reshaped
            attention = tf.reshape(attention, (-1, self.heads_num, size, size))

        attention = tf.nn.softmax(attention, axis=-1)
        x = tf.matmul(attention, v)
        x = tf.transpose(x, (0, 2, 1, 3))
        x = tf.reshape(x, (-1, size, channels))
        x = self.linear_layer(x)

        return x


# Swin Transformer 3D block
class SwinTransformer3DBlock(layers.Layer):
    """
    3D Swin Transformer block with W-MSA and SW-MSA.
    Applies (I) window-based MSA, (II) MLP, (III) shifted window MSA, and (IV) MLP again.
    Each sublayer is wrapped with pre-norm and residual connections. The attention mask for SW-MSA is built in `build`.

    Args:
        dimension (int): Embedding dimension.
        heads_num (int): Number of attention heads.
        window_size (int): Cubic window size (D = H = W).
        mlp_ratio (float, optional): Hidden size multiplier for MLP. Default: 2.0.
        dropout (float, optional): Dropout rate for MLP outputs. Default: 0.1.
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
        self.w_msa1 = WindowMultiHeadAttention3D(dimension=dimension, window_size=self.window_size, heads_num=heads_num)
        self.w_msa2 = WindowMultiHeadAttention3D(dimension=dimension, window_size=self.window_size, heads_num=heads_num)
        self.dropout_layer = layers.Dropout(dropout)
        self.mlp1 = tf.keras.Sequential([layers.Dense(units=dimension * mlp_ratio, activation='gelu'),
                                         layers.Dropout(dropout), layers.Dense(dimension), layers.Dropout(dropout)])
        self.mlp2 = tf.keras.Sequential([layers.Dense(units=dimension * mlp_ratio, activation='gelu'),
                                         layers.Dropout(dropout), layers.Dense(dimension), layers.Dropout(dropout)])

    def build(self, input_shape):
        """
        Build the SW-MSA attention mask.
        Constructs a mask that reduces attention between tokens from different
        cyclic-shift areas when using shifted windows.

        Args:
           input_shape (tuple): Shape (batch_size, depth, height, width, channels).
        Notes:
           • Produces `self.attn_mask` with shape (num_windows, S, S) where
             S = window_size**3. The mask is 0 for same-area pairs and a
             negative large value (e.g., -100) for different areas to down-weight
             attention after softmax.
        """

        _, depth, height, width, _ = input_shape

        d_slices = (
            slice(0, -self.window_size),
            slice(-self.window_size, -self.shift_size),
            slice(-self.shift_size, None),
        )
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
        mask_array = np.zeros((1, depth, height, width, 1))
        idx = 0
        for d in d_slices:
            for h in h_slices:
                for w in w_slices:
                    mask_array[:, d, h, w, :] = idx
                    idx += 1
        mask_array = tf.convert_to_tensor(mask_array)

        # Split mask to windows
        mask_windows = split_to_3d_windows(mask_array, self.window_size, shifted=False)

        # Compare values (areas) using subtraction
        mask_windows = tf.reshape(mask_windows, [-1, self.window_size * self.window_size * self.window_size])
        #shape: (1, depth / window_size, height / window_size, width / window_size, window_size^3)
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
        ) #shape: (window_size ** 2, window_size ** 2, window_size ** 2) e. g. (64, 64, 64)

    def call(self, x, *args, **kwargs):
        """
        Forward pass through the 3D Swin Transformer block.

        Args:
            x (tf.Tensor): Input tensor of shape (batch_size, depth, height, width, channels).
        Returns:
            tf.Tensor: Output tensor of the same shape as the input.
        """

        _, d_patches, h_patches, w_patches, channels = tf.shape(x)[0], tf.shape(x)[1], tf.shape(x)[2], tf.shape(x)[3], tf.shape(x)[4]
        # e.g. shape: (batch_size, 64, 64, 64, 96)

        x_shortcut = tf.reshape(x, (-1,  d_patches * h_patches * w_patches, channels)) # e.g. shape: (bs, 262144, 96)

        # Layer Normalization
        x = self.norm_layer1(x)

        # Split to windows
        x = split_to_3d_windows(x, self.window_size, shifted=False) # e.g. shape: (batch_size * 8^3, 8^3, 96)

        # W-MSA
        x = self.w_msa1(x, attn_mask=None) # e.g. shape: (batch_size * 8^3, 8^3, 96)

        # Reverse windows
        x = tf.reshape(x, (-1, self.window_size, self.window_size, self.window_size, channels)) # e.g. shape: (batch_size * 8^3, 8, 8, 8, 96)
        x = reverse_3d_windows_split(x, self.window_size, d_patches, h_patches, w_patches, shifted=False) # e.g. shape: (batch_size * ?, 8^2, 8^2, 8^2, 96)
        x = tf.reshape(x, (-1, d_patches * h_patches * w_patches, channels)) # e.g. shape: (batch_size, 262144, 96)

        # Dropout
        x = self.dropout_layer(x)

        # Residual connection
        x = layers.Add()([x_shortcut, x]) # e.g. shape: (batch_size, 262144, 96)
        x_shortcut = x

        # Layer Normalization
        x = self.norm_layer2(x)

        # MLP
        x = self.mlp1(x) # e.g. shape: (batch_sizes, 262144, 96)

        # Residual connection
        x = layers.Add()([x_shortcut, x]) # e.g. shape: (batch_size, 262144, 96)
        x_shortcut = x

        # Layer Normalization
        x = self.norm_layer3(x)

        # Split to windows
        x = tf.reshape(x, (-1, d_patches, h_patches, w_patches, channels)) # e.g. shape: (batch_size, 64, 64, 64, 96)
        x = split_to_3d_windows(x, self.window_size, shifted=True) # e.g. shape: (batch_size * 8^3, 8^3, 96)

        # Shifted W-MSA
        x = self.w_msa2(x, attn_mask=self.attn_mask) # e.g. shape: (batch_size * 8^3, 8^3, 96)

        # Reverse windows
        x = tf.reshape(x, (-1, self.window_size, self.window_size, channels))
        x = reverse_3d_windows_split(x, self.window_size, d_patches, h_patches, w_patches, shifted=True)
        x = tf.reshape(x, (-1, d_patches * h_patches * w_patches, channels))

        #Dropout
        x = self.dropout_layer(x)

        # Residual connection
        x = layers.Add()([x_shortcut, x])
        x_shortcut = x

        # Layer Normalization
        x = self.norm_layer4(x)

        # MLP
        x = self.mlp2(x)

        # Residual connection
        x = layers.Add()([x_shortcut, x])

        x = tf.reshape(x, (-1, d_patches, h_patches, w_patches, channels))

        return x


# Patch Merging
class PatchMerging3D(layers.Layer):
    """
    3D Patch Merging.
    Downsamples a (D, H, W) feature volume by 2× along each spatial axis by
    concatenating 2×2×2 neighboring voxels along the channel dimension and projecting them back to `embedding_dim`.

    Args:
        embedding_dim (int): Output embedding dimension after the linear projection.
    """

    def __init__(self, embedding_dim):
        super().__init__()
        self.dimension = embedding_dim
        self.norm_layer = layers.LayerNormalization(axis=-1, epsilon=1e-4)
        self.linear_layer = tf.keras.layers.Dense(units=embedding_dim, use_bias=False)

    def call(self, x, *args, **kwargs):
        """
        Merge 2×2×2 neighboring voxels and project.

        Args:
            x (tf.Tensor): Input tensor of shape (batch_size, depth, height, width, channels).
        Returns:
            tf.Tensor: Downsampled tensor of shape (batch_size, depth/2, height/2, width/2, embedding_dim).
        Notes:
            • Spatial dimensions must be even.
        """

        x0 = x[:, 0::2, 0::2, 0::2, :]
        x1 = x[:, 1::2, 0::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, 0::2, :]
        x3 = x[:, 0::2, 0::2, 1::2, :]
        x4 = x[:, 1::2, 0::2, 1::2, :]
        x5 = x[:, 1::2, 1::2, 0::2, :]
        x6 = x[:, 0::2, 1::2, 1::2, :]
        x7 = x[:, 1::2, 1::2, 1::2, :]
        x = tf.concat([x0, x1, x2, x3, x4, x5, x6, x7], axis=-1)

        # Apply layer normalization
        x = self.norm_layer(x)
        # Apply linear reduction
        x = self.linear_layer(x)

        return x


# Patch Expanding
class PatchExpanding3D(layers.Layer):
    """
    3D Patch Expanding (upsampling).
    Increases spatial resolution by `expand_factor` along each axis using a
    learned linear projection followed by a reshape that distributes channels into (D, H, W) positions.

    Args:
        embedding_dim (int): Input embedding dimension.
        expand_factor (int): Upsampling factor per axis (e.g., 2).
    """

    def __init__(self, embedding_dim, expand_factor):
        super().__init__()
        #self.input_resolution = input_resolution
        self.dimension = embedding_dim
        self.expand_factor = expand_factor
        self.hidden_dim= 4 * embedding_dim
        self.linear_layer = layers.Dense(units=self.hidden_dim, use_bias=False)

    def call(self, x, *args, **kwargs):
        """
        Upsample a 3D feature volume by rearranging projected channels.

        Args:
            x (tf.Tensor): Input tensor of shape (batch_size, depth, height, width, channels).
        Returns:
            tf.Tensor: Upsampled tensor of shape (batch_size, depth * expand_factor, height * expand_factor,
                 width  * expand_factor, channels / (expand_factor**3)).
        Notes:
            • `channels` must be divisible by `expand_factor**3`.
        """
        x = self.linear_layer(x)
        batch_size, d_patches, h_patches, w_patches, channels = tf.shape(x)[0], tf.shape(x)[1], tf.shape(x)[2], tf.shape(x)[3], tf.shape(x)[4]
        ex_fa = self.expand_factor
        x = tf.reshape(x, (-1, d_patches, ex_fa, h_patches, ex_fa, w_patches, ex_fa, channels // (ex_fa ** 3)))
        x = tf.transpose(x, [0, 1, 3, 5, 2, 4, 6, 7])
        x = tf.reshape(x, (-1, d_patches * ex_fa, h_patches * ex_fa, w_patches * ex_fa, channels // (ex_fa ** 3)))

        return x


# Encoder Stage block
def encoder_stage(layer_num, dimension, heads_num, window_size, x, mlp_ratio=2.0, dropout=0.1, patch_embedding=False):
    """
    Encoder stage for Swin-UNet 3D.
    Applies either patch embedding with positional encoding (first stage) or 3D patch merging (subsequent stages),
    followed by `layer_num` instances of `SwinTransformer3DBlock`.

    Args:
        layer_num (int): Number of `SwinTransformer3DBlock` layers in the stage.
        dimension (int): Embedding dimension used in this stage.
        heads_num (int): Number of attention heads.
        window_size (int): Cubic window size (D = H = W).
        x (tf.Tensor): Input tensor of shape (batch_size, D, H, W, C).
        mlp_ratio (float, optional): Hidden size multiplier for MLP. Default: 2.0.
        dropout (float, optional): Dropout rate in the MLPs. Default: 0.1.
        patch_embedding (bool, optional): If True, use `PatchEmbeddingAndPositionEncoding3D`;
            otherwise use `PatchMerging3D`.
    Returns:
        tf.Tensor: Output tensor of shape (batch_size, D', H', W', dimension).
    """

    patch_layer = None
    if patch_embedding:
        patch_layer = PatchEmbeddingAndPositionEncoding3D(patch_size=2, embedding_dim=dimension)
    else:
        patch_layer = PatchMerging3D(embedding_dim=dimension)

    x = patch_layer(x)
    for i in range(layer_num):
        x = SwinTransformer3DBlock(dimension=dimension,
                                 heads_num=heads_num,
                                 window_size=window_size,
                                 mlp_ratio=mlp_ratio,
                                 dropout=dropout
                                 )(x)
    return x


# Decoder Stage block
def decoder_stage(layer_num, dimension, heads_num, window_size, x, skip_conn, mlp_ratio=2.0, dropout=0.1):
    """
    Decoder stage for Swin-UNet 3D.
    Upsamples the input via `PatchExpanding3D`, concatenates the corresponding encoder skip connection,
    restores channel dimension, and applies `layer_num` instances of `SwinTransformer3DBlock`.

    Args:
        layer_num (int): Number of `SwinTransformer3DBlock` layers in the stage.
        dimension (int): Embedding dimension used in this stage (after concat/proj).
        heads_num (int): Number of attention heads.
        window_size (int): Cubic window size (D = H = W).
        x (tf.Tensor): Decoder input tensor.
        skip_conn (tf.Tensor): Skip connection tensor from the encoder path.
        mlp_ratio (float, optional): Hidden size multiplier for MLP. Default: 2.0.
        dropout (float, optional): Dropout rate in the MLPs. Default: 0.1.
    Returns:
        tf.Tensor: Output tensor of shape (batch_size, D', H', W', dimension).
    """

    patch_expanding_layer = PatchExpanding3D(embedding_dim=dimension, expand_factor=2)
    back_dim_layer = layers.Dense(dimension)

    x = patch_expanding_layer(x)
    x = tf.concat([x, skip_conn], axis=-1)
    x = back_dim_layer(x)
    for i in range(layer_num):
        x = SwinTransformer3DBlock(
            dimension=dimension,
            heads_num=heads_num,
            window_size=window_size,
            mlp_ratio=mlp_ratio,
            dropout=dropout
        )(x)

    return x


##### MODEL STRUCTURE #####

# Swin-UNet 3D Model
def swin_unet_3d_model(input_shape, num_classes):
    """
    Build a Swin-UNet 3D model for multi-class volumetric segmentation.

    The network follows an encoder–bottleneck–decoder design using 3D Swin
    Transformer blocks, 3D patch merging/expanding, and skip connections.
    The final head is a 1×1×1 convolution with softmax activation.

    Args:
      input_shape (tuple[int, int, int, int]): Input volume shape as (depth, height, width, channels).
      num_classes (int): Number of output classes for segmentation.
    Returns:
      tf.keras.Model: Keras model that maps (batch_size, depth, height, width, channels) →
          (batch_size, depth, height, width, num_classes).
    Notes:
      • Typical base channel config: 96, 192, 384, 768 across the pyramid.
      • Ensure spatial dims are divisible by 2 at each downsampling level
        and by `window_size` for window partitioning.
    """

    img_deep, img_height, img_width, img_channels = input_shape
    inputs = tf.keras.Input((img_deep, img_height, img_width, img_channels))
    channels = 96 #96, 192, 384, 768

    # Encoder
    x1 = encoder_stage(layer_num=2, dimension=channels, heads_num=8, window_size=8, x=inputs,
                       mlp_ratio=4.0, dropout=0.0, patch_embedding=True)
    # x1 = (B, H/2, W/2, D/2, C)
    x2 = encoder_stage(layer_num=2, dimension=2 * channels, heads_num=8, window_size=8, x=x1,
                       mlp_ratio=4.0, dropout=0.1)
    # x2 = (B, H/4, W/4, D/4, 2C)
    x3 = encoder_stage(layer_num=2, dimension=4 * channels, heads_num=4, window_size=8, x=x2,
                       mlp_ratio=2.0, dropout=0.2)
    # x3 = (B, H/8, W/8, D/8, 4C)

    # Bottleneck
    x4 = encoder_stage(layer_num=2, dimension=8 * channels, heads_num=4, window_size=8, x=x3,
                       mlp_ratio=2.0, dropout=0.2)
    # x4 = (B, H/16, W/16, D/16, 8C)

    # Decoder
    x3_d = decoder_stage(layer_num=2, dimension=4 * channels, heads_num=4, window_size=8, x=x4, skip_conn=x3,
                         mlp_ratio=2.0, dropout=0.2)
    # x3_d = (B, H/8, W/8, D/8, 4C)
    x2_d = decoder_stage(layer_num=2, dimension=2 * channels, heads_num=8, window_size=8, x=x3_d, skip_conn=x2,
                         mlp_ratio=4.0, dropout=0.1)
    # x2_d = (B, H/4, W/4, D/4 2C)
    x1_d = decoder_stage(layer_num=2, dimension=channels, heads_num=8, window_size=8, x=x2_d, skip_conn=x1,
                         mlp_ratio=4.0, dropout=0.0)
    # x1_d = (B, H/2, W/2, D/2, C)
    x_expand = PatchExpanding3D(embedding_dim=channels, expand_factor=2)(x1_d)
    # x_expand = (B, H, W, D, 2)

    outputs = layers.Conv3D(num_classes, kernel_size=(1, 1, 1), activation='softmax')(x_expand)

    return tf.keras.Model([inputs], [outputs])