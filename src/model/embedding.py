import tensorflow as tf
import numpy as np

class PatchEmbeddingAndPositionEncoding(tf.keras.layers.Layer):
    def __init__(self, patch_size, embedding_dim):
        """
        Initialize the layer for patch embedding and positional encoding.
        Patch partition and embedding is done by Convolutional layer.

        Args:
            patch_size (int): Size of single patch (one spatial dimension).
            embedding_dim (int): Dimension of the embedding vector.
        """
        super().__init__()
        self.patch_size = patch_size
        self.embedding_dim = embedding_dim
        self.patch_embedding = tf.keras.layers.Conv2D(filters=embedding_dim,
                                             kernel_size=patch_size,
                                             strides=patch_size,
                                             padding='valid')
        # alternative: use trainable=False to make encoding fixed
        self.positional_encoding = None

    def build(self, input_shape):
        """
        Generates positional encoding when the layer is built.
        Args:
            input_shape: Shape of the input tensor.
        """
        # Calculate grid size from input shape
        grid_size_h = input_shape[1] // self.patch_size
        grid_size_w = input_shape[2] // self.patch_size
        self.positional_encoding = self._generate_positional_encoding((grid_size_h, grid_size_w), self.embedding_dim)

    def _generate_positional_encoding(self, grid_size, embedding_dim):
        """
        Generates a positional encoding for a grid of patches
        Args:
            grid_size (tuple): Number of patches along 2 dimensions (e.g., (64, 64)).
            embedding_dim (int): Embedding dimensionality.
        Returns:
            tf.Tensor: Positional encoding of shape (grid_size * grid_size, embedding_dim).
        """
        h, w = grid_size
        position = np.arange(h * w).reshape((h, w))
        position = position.flatten()[:, np.newaxis]

        div_term = np.exp(np.arange(0, embedding_dim, 2) * -np.log(10000.0) / embedding_dim)
        pos_enc = np.zeros((h * w, embedding_dim))
        pos_enc[:, 0::2] = np.sin(position * div_term) # set the odd values
        pos_enc[:, 1::2] = np.cos(position * div_term) # set the even values

        return tf.constant(pos_enc, dtype=tf.float32)

    def call(self, inputs, *args, **kwargs):
        # Apply Conv2D to embed patches
        patches = self.patch_embedding(inputs)  # Shape: (batch_size, grid_size_h, grid_size_w, embedding_dim)

        # Flatten spatial dimensions to match positional encoding
        batch_size = tf.shape(patches)[0]
        grid_size_h = tf.shape(patches)[1]
        grid_size_w = tf.shape(patches)[2]
        embedding_dim = tf.shape(patches)[-1]
        patches = tf.reshape(patches, (batch_size, -1, embedding_dim))

        # Add positional encoding
        pos_enc = tf.expand_dims(self.positional_encoding, axis=0)  # (1, grid_size*grid_size, embedding_dim)
        patches += pos_enc

        patches = tf.reshape(patches, (batch_size, grid_size_h, grid_size_w, embedding_dim))

        return patches


class PatchEmbeddingAndPositionEncoding2D(tf.keras.layers.Layer):
    def __init__(self, patch_size, embedding_dim):
        """
        Initialize the layer for patch embedding and 2D positional encoding.
        Patch partition and embedding is done by Convolutional layer.

        Args:
            patch_size (int): Size of single patch (one spatial dimension).
            embedding_dim (int): Dimension of the embedding vector.
        """
        super().__init__()
        self.patch_size = patch_size
        self.embedding_dim = embedding_dim
        self.patch_embedding = tf.keras.layers.Conv2D(filters=embedding_dim,
                                             kernel_size=patch_size,
                                             strides=patch_size,
                                             padding='valid')
        self.positional_encoding = None

    def build(self, input_shape):
        """
        Generates positional encoding when the layer is built.
        Args:
            input_shape: Shape of the input tensor.
        """

        # Calculate grid size (patches number) from input shape
        h_patches_n = input_shape[1] // self.patch_size
        w_patches_n = input_shape[2] // self.patch_size
        self.positional_encoding = self._generate_positional_encoding(h_patches_n, w_patches_n, self.embedding_dim)

    def _generate_positional_encoding(self, height, width, embedding_dim):
        """
        Generate 2D positional encoding.
        Args:
            height (int): Height of the 2D grid.
            width (int): Width of the 2D grid.
            embedding_dim (int): Total embedding dimension (should be divisible by 2).
        Returns:
            tensor: 2D positional encoding of shape (height, width, embedding_dim).
        """

        y_pos, x_pos = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
        # Expand to (height, width, 1)
        x_pos = np.expand_dims(x_pos, axis=-1)
        y_pos = np.expand_dims(y_pos, axis=-1)

        div_term = np.exp(np.arange(0, embedding_dim, 4) * -np.log(10000.0) / embedding_dim)

        x_pos_enc = np.zeros((height, width, embedding_dim // 2))
        x_pos_enc[:, :, 0::2] = np.sin(x_pos * div_term)
        x_pos_enc[:, :, 1::2] = np.cos(x_pos * div_term)

        y_pos_enc = np.zeros((height, width, embedding_dim // 2))
        y_pos_enc[:, :, 0::2] = np.sin(y_pos * div_term)
        y_pos_enc[:, :, 1::2] = np.cos(y_pos * div_term)

        pos_enc = np.concatenate([y_pos_enc, x_pos_enc], axis=-1)  # Shape: (height, width, embedding_dim)
        return tf.constant(pos_enc, dtype=tf.float32)

    def call(self, inputs, *args, **kwargs):
        # Apply Conv2D to embed patches
        patches = self.patch_embedding(inputs)  # Shape: (batch_size, grid_size_h, grid_size_w, embedding_dim)
        # Add positional encoding
        pos_enc = tf.expand_dims(self.positional_encoding, axis=0)  # (1, grid_size*grid_size, embedding_dim)
        patches += pos_enc

        return patches


class PatchEmbeddingAndPositionEncoding3D(tf.keras.layers.Layer):
    def __init__(self, patch_size, embedding_dim):
        """
        Initialize the layer for patch embedding and 3D positional encoding.
        Patch partition and embedding is done by Convolutional layer.

        Args:
            patch_size (int): Size of single patch (one spatial dimension).
            embedding_dim (int): Dimension of the embedding vector.
        """
        super().__init__()
        self.patch_size = patch_size
        self.embedding_dim = embedding_dim
        self.patch_embedding = tf.keras.layers.Conv3D(filters=embedding_dim,
                                             kernel_size=patch_size,
                                             strides=patch_size,
                                             padding='valid')
        self.positional_encoding = None

    def build(self, input_shape):
        """
        Generates positional encoding when the layer is built.
        Args:
            input_shape: Shape of the input tensor.
        """
        # Calculate grid size (patches number) from input shape
        d_patches_n = input_shape[1] // self.patch_size
        h_patches_n = input_shape[2] // self.patch_size
        w_patches_n = input_shape[3] // self.patch_size
        self.positional_encoding = self._generate_positional_encoding(d_patches_n, h_patches_n, w_patches_n, self.embedding_dim)

    def _generate_positional_encoding(self, depth, height, width, embedding_dim):
        """
        Generate 3D positional encoding.

        Args:
            depth (int): Depth of the 3D grid.
            height (int): Height of the 3D grid.
            width (int): Width of the 3D grid.
            embedding_dim (int): Total embedding dimension (should be divisible by 3).

        Returns:
            np.ndarray: 3D positional encoding of shape (depth, height, width, embedding_dim).
        """

        z_pos, y_pos, x_pos, = np.meshgrid(np.arange(depth), np.arange(height), np.arange(width), indexing="ij")
        # Expand to (height, width, depth, 1)
        x_pos = np.expand_dims(x_pos, axis=-1)
        y_pos = np.expand_dims(y_pos, axis=-1)
        z_pos = np.expand_dims(z_pos, axis=-1)

        div_term = np.exp(np.arange(0, embedding_dim, 6) * -np.log(10000.0) / embedding_dim)

        x_pos_enc = np.zeros((depth, height, width, embedding_dim // 3))
        x_pos_enc[:, :, :, 0::2] = np.sin(x_pos * div_term)
        x_pos_enc[:, :, :, 1::2] = np.cos(x_pos * div_term)

        y_pos_enc = np.zeros((depth, height, width, embedding_dim // 3))
        y_pos_enc[:, :, :, 0::2] = np.sin(y_pos * div_term)
        y_pos_enc[:, :, :, 1::2] = np.cos(y_pos * div_term)

        z_pos_enc = np.zeros((depth, height, width, embedding_dim // 3))
        z_pos_enc[:, :, :, 0::2] = np.sin(z_pos * div_term)
        z_pos_enc[:, :, :, 1::2] = np.cos(z_pos * div_term)

        pos_enc = np.concatenate([z_pos_enc, y_pos_enc, x_pos_enc], axis=-1)  # Shape: (depth, height, width, embedding_dim)
        return tf.constant(pos_enc, dtype=tf.float32)

    def call(self, inputs, *args, **kwargs):
        # Apply Conv3D to embed patches
        patches = self.patch_embedding(inputs)  # Shape: (batch_size, grid_size_d, grid_size_h, grid_size_w, embedding_dim)
        # Add positional encoding
        pos_enc = tf.expand_dims(self.positional_encoding, axis=0)
        patches += pos_enc

        return patches


class LinearPatchEmbeddingAndPositionEncoding(tf.keras.layers.Layer):
    def __init__(self, batch_size, channels_n, patch_size, embedding_dim):
        """
        Initialize the layer for patch embedding and positional encoding.
        Patch embedding is performed in 2 steps:
        1. Patch Partitioning
        2. Linear Embedding (Fully connected layer)

        Args:
            batch_size (int): Number of elements in batch.
            channels_n (int): Number of channels (4th dimension of input).
            patch_size (int): Size of single patch (one spatial dimension).
            embedding_dim (int): Dimension of the embedding vector.
        """
        super().__init__()
        self.batch_size = batch_size
        self.channels_n = channels_n
        self.patch_size = patch_size
        self.grid_size = int(128 / patch_size) # The number of patches along one spatial dimension (i.e. 64 for 64x64).
        self.embedding_dim = embedding_dim
        self.patch_embedding = tf.keras.layers.Dense(embedding_dim,
                                                     input_shape=(batch_size, self.grid_size * self.grid_size * channels_n, ),
                                                     activation=None)
        self.positional_encoding = self._generate_positional_encoding(self.grid_size, embedding_dim)

    def _generate_positional_encoding(self, grid_size, embedding_dim):
        """
        Generates a positional encoding for a grid of patches
        Args:
            grid_size (int): Number of patches along one dimension (e.g., 64).
            embedding_dim (int): Embedding dimensionality.
        Returns:
            tf.Tensor: Positional encoding of shape (grid_size * grid_size, embedding_dim).
        """
        position = np.arange(grid_size * grid_size).reshape((grid_size, grid_size))
        position = position.flatten()[:, np.newaxis]

        div_term = np.exp(np.arange(0, embedding_dim, 2) * -np.log(10000.0) / embedding_dim)
        # Positional encoding size is (patches number, embedding dimension)
        pos_enc = np.zeros((grid_size * grid_size, embedding_dim))
        pos_enc[:, 0::2] = np.sin(position * div_term) # set the odd values
        pos_enc[:, 1::2] = np.cos(position * div_term) # set the even values

        return tf.constant(pos_enc, dtype=tf.float32)

    def call(self, inputs, *args, **kwargs):
        patches = tf.image.extract_patches(
            images=inputs,
            sizes=[1, self.patch_size, self.patch_size, 1],
            strides=[1, self.patch_size, self.patch_size, 1],
            rates=[1, 1, 1, 1],
            padding='valid'
        )

        # Flatten the grid of patches into a sequence
        batch_size, grid_size, _, patch_size = tf.shape(patches)
        patches = tf.reshape(patches, (batch_size, grid_size * grid_size, patch_size))

        # Apply patch embedding
        embedded_patches = self.patch_embedding(patches)
        self.positional_encoding = tf.tile(tf.expand_dims(self.positional_encoding, axis=0), [inputs.shape[0], 1, 1])
        # Add positional encoding
        embedded_patches += self.positional_encoding

        return embedded_patches
