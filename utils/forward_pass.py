import numpy as np
from typing import List, Dict, Tuple, Literal


# Below is for multiple convolutional layers
def init_params_conv_layers(input_channels_n: int, conv_layers_dim: List[Tuple[int, int, int]]) -> List[List[np.ndarray]]:
    """Initialize parameters (weights and biases) for multiple convolutional layers.

    Args:
        input_channels_n (int): Number of input channels.
        conv_layers_dim (List[Tuple[int,int, int]]): 
            A list where each element is a list representing the number of filters and their spatial dimensions for each conv layer.
            Specifically, it is [conv_layer1_dim, ..., conv_layern_dim] where each conv_layer_dim is [filter_n (for first layer it is input's channels_n), filter_h, filter_w].

    Returns:
        List[List[np.ndarray]]: 
            A list of weights and biases for each conv layer.
            Specifically, it is [Wb_conv_layer1,...,Wb_conv_layern] where each Wb_conv_layer is [W, b] for n filters of shape W.shape = (filter_n, channels_n, filter_h, filter_w), b.shape = (filter_n,).

    """ 
    Wb_list = []
    channels_n = input_channels_n
    
    for (filter_n, filter_h, filter_w) in conv_layers_dim:
        W = np.random.randn(filter_n, channels_n, filter_h, filter_w)*np.sqrt(2/(channels_n*filter_h*filter_w)) # use He initialization for ReLU to avoid exploding gradient
        b = np.zeros((filter_n,)) # often initialize to zeros or small constants in He
        Wb_list.append([W, b])
        channels_n = filter_n  # output filter_n become input channels for next layer

    return Wb_list


# Below is for one convolutional layer
def forward_getInterValues_conv_layer(X: np.ndarray, Wb: List[np.ndarray], filter_shape: List[Tuple[int, int]], stride: int, same_padding: bool, pad_shape: Tuple[int,int] | None) -> Dict[str, np.ndarray | int]:
    """Perform forward pass of a single convolutional layer with ReLU activation, with padding as options.

    Args:
        X (np.ndarray): Input tensor of shape (sample_n, channels_n, height, width).
        Wb (List[np.ndarray]): the layer's [W, b] for n filters of shape W.shape = (filter_n, channels_n, filter_h, filter_w), b.shape = (filter_n,).
        filter_shape (Tuple[int,int]): (filter_h, filter_w).
        stride (int): Stride of convolution.
        same_padding (bool): Whether to apply "same" zero-padding to preserve spatial size.
        pad_shape (Tuple[int,int] | None): Customized (pad_h, pad_w) used when same_padding is False, none when same_padding is True.

    Returns:
        Dict[str, np.ndarray | int]: Dictionary containing intermediate values for next layer input and later backprop:
            - "X_padded": Padded input.
            - "stride": Stride used.
            - "pad_h", "pad_w": Padding applied.
            - "out_before_relu": Convolution output before ReLU.
            - "relu_mask": Mask (1 for positive values, 0 otherwise).
            - "out_after_relu": Output after applying ReLU.

    """
    sample_n, _, height, width = X.shape
    filter_n, _, filter_h, filter_w = Wb[0].shape
    if same_padding == True: # pad to keep output the same shape of input
        pad_h = int(np.ceil((2*(stride-1)*height-stride+filter_shape[0])/2))
        pad_w = int(np.ceil((2*(stride-1)*width-stride+filter_shape[1])/2))
    else:
        pad_h = pad_shape[0]
        pad_w = pad_shape[1]

    # Pad input X with zeros
    X_padded = np.pad(
        X,
        ((0, 0), (0, 0), (pad_h, pad_h), (pad_w, pad_w)),
        mode='constant',
        constant_values=0
    )

    # Calculate output dimensions and initialize output
    out_h = (X_padded.shape[2]-filter_h)//stride + 1
    out_w = (X_padded.shape[3]-filter_w)//stride + 1
    out = np.zeros((sample_n, filter_n, out_h, out_w))

    # Perform convolution
    for n in range(sample_n):
        for f in range(filter_n):
            for i in range(out_h):
                for j in range(out_w):
                    # Calculate the region in the input that corresponds to the current output location (i, j)
                    h_start = i*stride
                    h_end = h_start + filter_h
                    w_start = j*stride
                    w_end = w_start + filter_w
                    region = X_padded[n, :, h_start:h_end, w_start:w_end]
                    # Fill in the output
                    out[n, f, i, j] = np.sum(region*Wb[0][f]) + Wb[1][f]
    
    # Apply Relu as the activation function and create a boolean mask for later use in backward propagation
    out_relu = np.maximum(0, out)
    relu_mask = (out > 0).astype(np.float32)

    # Pack inter values for backward propagation later
    InterValues = {
        "X_padded": X_padded,
        "stride": stride,
        "pad_h": pad_h,
        "pad_w": pad_w,
        "out_before_relu": out,
        "relu_mask": relu_mask,
        "out_after_relu": out_relu
    }

    return InterValues


# Below is for one pooling layer
def forward_getInterValues_pooling_layer(X: np.ndarray, pool_type: Literal['max', 'average'], pool_shape: Tuple[int,int], stride: int) -> Dict[str, np.ndarray | Tuple[int,int] | str | int]:
    """Perform forward pass of a pooling layer, with max and average pooling as options.

    Args:
        X (np.ndarray): Input tensor of shape (sample_n, channels_n, height, width).
        pool_type (str): "max" or "average".
        pool_shape (Tuple[int,int]): (pool_h, pool_w).
        stride (int): Stride for pooling.

    Returns:
        Dict[str, np.ndarray | Tuple[int,int] | str | int]:
            - "X_shape": Original shape of X.
            - "pool_type": Pooling type used.
            - "pool_size": Pooling window size.
            - "stride": Stride used.
            - "mask": Mask used for max pooling (None if average pooling).
            - "out": Output tensor after pooling.

    """
    sample_n, channels_n, height, width = X.shape
    pool_h, pool_w = pool_shape

    # Calculate output dimensions and initialize output
    out_h = (height - pool_h)//stride + 1
    out_w = (width - pool_w)//stride + 1
    out = np.zeros((sample_n, channels_n, out_h, out_w))

    # Initialize mask
    mask = np.zeros_like(X) if pool_type == 'max' else None

    for n in range(sample_n):
        for c in range(channels_n):
            for i in range(out_h):
                for j in range(out_w):
                    h_start = i*stride
                    h_end = h_start + pool_h
                    w_start = j*stride
                    w_end = w_start + pool_w
                    # Calculate the region in the input that corresponds to the current output location (i, j)
                    region = X[n, c, h_start:h_end, w_start:w_end]
                    # Pooling the output
                    if pool_type == 'max':
                        max_val = np.max(region)
                        out[n, c, i, j] = max_val
                        # Create a boolean mask that marks which elements in the window equal the max, store it and used later during backward propagation to route gradients
                        mask_region = (region == max_val)
                        mask[n, c, h_start:h_end, w_start:w_end] += mask_region
                    elif pool_type == 'average':
                        out[n, c, i, j] = np.mean(region) # No mask is needed for backward propagation

    InterValues = {
        'X_shape': X.shape,
        'pool_type': pool_type,
        'pool_size': (pool_h, pool_w),
        'stride': stride,
        'mask': mask,
        "out": out
    }

    return InterValues


# Below are for FC layers
def init_params_FC_layers(input_dim: int, labels_n: int, hidden_layers_dim: List[int]) -> List[List[np.ndarray]]:
    """Initialize parameters for fully connected layers.

    Args:
        input_dim (int): Number of input classes, for cnn it is the flattened input size (channels*height*width from conv layers).
        labels_n (int): Number of output classes.
        hidden_layers_dim (List[int]):
            A List of hidden layer sizes.
            Specifically, it is [hidden_layer1_neuron_n,...,hidden_layern_neuron_n].

    Returns:
        List[List[np.ndarray]]:
            A list of weights and biases for each FC layer:
            Specifically, it is [Wb_hidden_layer_1, Wb_hidden_layer2,...,Wb_output_layer] where each Wb is [W, b].
    """
    Wb_list = []
    layers_dim = [input_dim] + hidden_layers_dim + [labels_n]

    for i in range(len(layers_dim)-1):
        W = np.random.randn(layers_dim[i], layers_dim[i+1])*np.sqrt(2/layers_dim[i]) # use He initialization
        b = np.zeros((1, layers_dim[i+1])) # often initialize to zeros or small constants in He
        Wb_list.append([W, b])
    
    return Wb_list


def forward_getZA_FC_layers(X: np.ndarray, Wb_list: List[List[np.ndarray]]) -> List[List[np.ndarray]]:
    """Perform forward pass of fully connected layers with ReLU for hidden layers and Softmax for the output layer.

    Args:
        X (np.ndarray): Input tensor of shape (sample_n, class_n).
        Wb_list (List[List[np.ndarray]]): A list of [W, b] for each FC layer.

    Returns:
        List[List[np.ndarray]]: 
            A list of [Z, A] for each layer.
            Specifically, it is [hidden_layer1_ZA, hidden_layer2_ZA,...,output_ZA] where each ZA is [Z(before activation), A(after activation)].

    """
    ZA_list = []
    
    # For hidden layers if present, apply ReLU as the activate function
    if len(Wb_list)>1: # ensure there is hidden layer
        for Wb in Wb_list[0:-1]:
            Z = X.dot(Wb[0]) + Wb[1]
            X = np.maximum(0, Z) # this is the A, for looping we name it X
            ZA_list.append([Z, X])
    
    # For output layer, apply Softmax
    Z = X.dot(Wb_list[-1][0]) + Wb_list[-1][1]
    exp_Z = np.exp(Z-np.max(Z, axis=1, keepdims=True))
    A = exp_Z/np.sum(exp_Z, axis=1, keepdims=True)
    ZA_list.append([Z, A])
    
    return ZA_list