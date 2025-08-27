import numpy as np
from typing import List, Dict, Tuple


# Below is for one convolutional layer
def backward_gerGrad_conv_layer(dout: np.ndarray, Wb: List[np.ndarray], InterValues: Dict[str, np.ndarray | int]) -> Tuple[np.ndarray, List[Tuple[np.ndarray, np.ndarray]]]:
    """Calculate gradients for a single convolutional layer using Categorical Cross-Entropy loss.

    Args:
        dout (np.ndarray): Gradient of the loss with respect to the layer's output, passed from next layer of shape (sample_n, filter_n, height_out, width_out).
        Wb (List[np.ndarray]): A list of weights and bias of the layer, specifically it is [W, b] of shape W.shape = (filter_n, channels_n, filter_h, filter_w), b.shape = (filter_n,).
        InterValues (Dict[str, np.ndarray | int]): Dictionary of intermediate values from the forward pass, including keys: 'X_padded', 'stride', 'pad_h', 'pad_w', 'relu_mask'.

    Returns:
        Tuple[np.ndarray, List[Tuple[np.ndarray, np.ndarray]]]:
            A tuple of dX, [dW, db]
            dX: Gradient with respect to input X, shape same as original X
            dW: Gradient with respect to weights, shape same as W
            db: Gradient with respect to biases, shape same as b

    """
    X_padded, stride, pad_h, pad_w, relu_mask = InterValues["X_padded"], InterValues["stride"], InterValues["pad_h"], InterValues["pad_w"], InterValues["relu_mask"]
    sample_n, filter_n, height_out, width_out = dout.shape
    _, _, filter_h, filter_w = Wb[0].shape
    _, _, height_padded, width_padded = X_padded.shape

    # First, back propagate ReLU
    dout_relu = dout*relu_mask

    # Second, back propagate convolution
    dX_padded = np.zeros_like(X_padded)
    dW = np.zeros_like(Wb[0])
    db = np.zeros_like(Wb[1])

    for n in range(sample_n):
        for f in range(filter_n):
            for i in range(height_out):
                for j in range(width_out):
                    # Calculate current region in input
                    h_start = i*stride
                    h_end = h_start + filter_h
                    w_start = j*stride
                    w_end = w_start + filter_w
                    region = X_padded[n, :, h_start:h_end, w_start:w_end]
                    # Calculate gradients
                    dW[f] += region*dout_relu[n, f, i, j]
                    db[f] += dout_relu[n, f, i, j]
                    dX_padded[n, :, h_start:h_end, w_start:w_end] += Wb[0][f]*dout_relu[n, f, i, j]

    # Remove padding to get dX same shape as original X
    dX = dX_padded[:, :, pad_h:height_padded-pad_h, pad_w:width_padded-pad_w]

    return dX, [dW, db]


# Below is for one pooling layer
def backward_getGrad_pooling_layer(dout: np.ndarray, InterValues: Dict[str, np.ndarray | List[Tuple[int, int]] | str | int]) -> np.ndarray:
    """Calculate gradients for a single pooling layer using Categorical Cross-Entropy loss.

    Args:
        dout (np.ndarray): Gradient of the loss with respect to the layer's output, passed from next layer of shape (sample_n, filter_n, height_out, width_out).
        InterValues (Dict[str, np.ndarray | List[Tuple[int, int]] | str | int]): Dictionary of intermediate values from the forward pass, including keys: 'X_shape', 'pool_type', 'pool_size', 'stride', 'mask'.

    Returns:
        np.ndarray: Gradient with respect to input X, shape same as original input

    """
    X_shape, pool_type, (pool_h, pool_w), stride, mask= InterValues["X_shape"], InterValues["pool_type"], InterValues["pool_size"], InterValues["stride"], InterValues["mask"]
    sample_n, channels_n, _, _ = X_shape
    _, _, height_out, width_out = dout.shape

    # Back propagate pooling
    dX = np.zeros(X_shape)

    for n in range(sample_n):
        for c in range(channels_n):
            for i in range(height_out):
                for j in range(width_out):
                    h_start = i*stride
                    h_end = h_start + pool_h
                    w_start = j*stride
                    w_end = w_start + pool_w
                    if pool_type == "max":
                        # Gradient flows only to the max location
                        region_mask = mask[n, c, h_start:h_end, w_start:w_end]
                        dX[n, c, h_start:h_end, w_start:w_end] += region_mask*dout[n, c, i, j]
                    elif pool_type == "average":
                        # Gradient evenly distributed
                        grad = dout[n, c, i, j]/(pool_h*pool_w)
                        dX[n, c, h_start:h_end, w_start:w_end] += np.ones((pool_h, pool_w))*grad

    return dX


# Below are for FC layers
def backward_getGrad_FC_layers(X: np.ndarray, Y: np.ndarray, ZA_list: List[List[np.ndarray]], Wb_list: List[List[np.ndarray]]) -> Tuple[List[np.ndarray], np.ndarray]:
    """Calculate gradients for a fully connected (FC) network using Categorical Cross-Entropy loss.

    Args:
        X (np.ndarray): Input tensor of shape (sample_n, class_n).
        Y (np.ndarray): True labels, shape (N,).
        ZA_list (List[List[np.ndarray]]):
            A list of [Z, A] for each layer.
            Specifically, it is [hidden_layer1_ZA, hidden_layer2_ZA,...,output_ZA] where each ZA is [Z(before activation), A(after activation)].
        Wb_list (List[List[np.ndarray]]):
            A list of weights and biases for each layer.
            Specifically, it is [Wb_hidden_layer_1, Wb_hidden_layer2,...,Wb_output_layer] where each Wb is [W, b].

    Returns:
        Tuple[List[np.ndarray], np.ndarray]:
            A tuple of dWdb_list and dA.
            dWdb_list: [dWdb_hidden_layer1, dWdb_hidden_layer2,...,dWdb_output_layer] where each dWdb is [dW, db].
            dA: the gradient of loss w.r.t first layer's input, i.e. dX.

    """
    dWdb_list = [] 
    
    # First, back propagate the output layer
    # - encode real Y into possibility matrix to match output
    sample_n = Y.shape[0]
    class_n = ZA_list[-1][1].shape[1] # the last Z or A's first dim is the classes we want, e.g. 10 for MNIST 
    Y = Y.astype(int)
    Y_pmatrix = np.zeros((sample_n, class_n))
    Y_pmatrix[np.arange(sample_n), Y] = 1
    # - calculate the gradient
    dZ = ZA_list[-1][1]-Y_pmatrix # for softmax + cross-entropy, the formula of dZ (the gradient of loss w.r.t. Z at output layer) is simple, just Y_pred - Y_true.
    dW = ZA_list[-2][1].T.dot(dZ)/sample_n
    db = np.sum(dZ, axis=0, keepdims=True)/sample_n
    dWdb_list.insert(0, [dW, db])
    dA = dZ.dot(Wb_list[-1][0].T) # the gradient of loss w.r.t output layer's input, i.e. the previous layer's A

    # Second, back propagate the hidden layers if present
    if len(Wb_list)>1:
        def ReLU_grad(A): # the gradient of A to Z
            return (A>0).astype(float)
        for i in range(len(ZA_list)-2, -1, -1):
            dZ = dA*ReLU_grad(ZA_list[i][0])
            dW = ZA_list[i-1][1].T.dot(dZ)/sample_n if i>0 else X.T.dot(dZ)/sample_n
            db = np.sum(dZ, axis=0, keepdims=True)/sample_n
            dWdb_list.insert(0, [dW, db])
            dA = dZ.dot(Wb_list[i][0].T)

    return dWdb_list, dA # return dA for conv backprop