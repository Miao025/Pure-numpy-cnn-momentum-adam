import numpy as np
import time
from typing import Dict, List, Any, Tuple
from utils.forward_pass import init_params_conv_layers, init_params_FC_layers, forward_getInterValues_conv_layer, forward_getInterValues_pooling_layer, forward_getZA_FC_layers
from utils.back_prop import backward_gerGrad_conv_layer, backward_getGrad_pooling_layer, backward_getGrad_FC_layers
from utils.update_params import init_params_optimizer, update_params_conv_layers, update_params_FC_layers


def acc(A_final: np.ndarray, Y_true: np.ndarray) -> float:
    """Calculate the accuracy of predictions by comparing predicted labels to true labels.

    Args:
        A_final (np.ndarray): Final activation output from the model, shape (sample_n, class_n).
        Y_true (np.ndarray): True labels, shape (sample_n,).

    Returns:
        float: Accuracy as the proportion of correctly predicted labels.
    
    """
    # Check the epoch's accuracy as the portion of how many labels are guessed right
    Y_prep = np.argmax(A_final, axis=1) # get the cell of the biggest possibility along sample, so as to compare to Y_true
    sample_n = Y_true.shape[0]
    acc = np.sum(Y_prep == Y_true)/sample_n
    return acc


def go_one_epoch(X: np.ndarray, Y: np.ndarray, model_configs: Dict[str, Any], conv_Wb_list: List[Dict[str, np.ndarray]], fc_Wb_list: List[Dict[str, np.ndarray]], mode: str, train_configs: Dict[str, Any] | None = None, conv_optimizer_params: List[Dict[str, np.ndarray]] | None = None, fc_optimizer_params: List[Dict[str, np.ndarray]] | None = None) -> Tuple[List[Dict[str, np.ndarray]], List[Dict[str, np.ndarray]], List[Dict[str, np.ndarray]], List[Dict[str, np.ndarray]], float]:
    """Perform one epoch of training or validation on a convolutional neural network with optional pooling layers.

    Args:
        X (np.ndarray): Input data of shape (num_samples, channels, height, width).
        Y (np.ndarray): Ground-truth labels of shape (num_samples, ...).
        model_configs (Dict[str, Any]): Configuration dictionary for the model. Should contain:
            - 'name': Str of model name.
            - 'conv_layers_config': List of convolutional layer configurations (filter_n, filter_shape, stride, same_padding, pad_shape).
            - 'pooling_layers_config': List of pooling layer configurations (pool_type, pool_shape, stride) or None for layers without pooling.
            - 'fc_layers_config': List of fully connected layer configuration (hidden_layer1_neuron_n,...,hidden_layern_neuron_n).
        conv_Wb_list (List[Dict[str, np.ndarray]]): List of convolutional layer weights and biases.
        fc_Wb_list (List[Dict[str, np.ndarray]]): List of fully connected layer weights and biases.
        mode (str): 'train' or 'val'.
        train_configs (Dict[str, Any]): Defaults to None. if mode is 'train', then training configuration should contain:
            - 'batch_n': Number of batches per epoch.
            - 'learning_rate': Learning rate for backprop.
            - 'max_epochs': maximum epoch times.
            - 'early_strop_acc': accuracy for early stopping.
            - 'optimizer': Optimizer type ('sgd', 'momentum', 'adam').
        conv_optimizer_params (Optional[List[Dict[str, np.ndarray]]]): Optimizer parameters for convolutional layers, defaults to None.
        fc_optimizer_params (Optional[List[Dict[str, np.ndarray]]]): Optimizer parameters for fully connected layers, defaults to None.

    Returns:
        Tuple containing:
            - Updated conv_Wb_list (not updated if mode=='val').
            - Updated fc_Wb_list (not updated if mode=='val').
            - Updated conv_optimizer_params (not updated if mode=='val').
            - Updated fc_optimizer_params (not updated if mode=='val').
            - Training accuracy (float) if mode=='train', or validation accuracy if mode=='val'.

    """
    # Shuffle the dataset
    sample_n = Y.shape[0]
    indices = np.random.permutation(sample_n) # note that the random state will be different each time call this function, good for later multi-epoch train
    X = X[indices]
    Y = Y[indices]
     
    # Train in mini-batches or val in full-batch
    if mode == 'train':
        batch_size = sample_n//train_configs['batch_n']
        A_final = []
    else:
        batch_size = sample_n

    for i in range(0, sample_n, batch_size):
        print(f"Forward pass of sample {i+1} to sample {i+batch_size+1} starts.")
        X_batch = X[i:(i+batch_size)]
        Y_batch = Y[i:(i+batch_size)]
        
        # Conv + pooling forward pass
        conv_InterValues_list = []
        pool_InterValues_list = []
        current_input = X_batch
        for layer_idx, conv_Wb in enumerate(conv_Wb_list):
            # Conv forward pass
            conv_InterValues = forward_getInterValues_conv_layer(
                X=current_input,
                Wb=conv_Wb,
                filter_shape=model_configs['conv_layers_config'][layer_idx]['filter_shape'],
                stride=model_configs['conv_layers_config'][layer_idx]['stride'],
                same_padding=model_configs['conv_layers_config'][layer_idx]['same_padding'],
                pad_shape=model_configs['conv_layers_config'][layer_idx]['pad_shape']
            )
            conv_InterValues_list.append(conv_InterValues)
            current_input = conv_InterValues["out_after_relu"]
            # Pool forward pass if present
            if model_configs['pooling_layers_config']:
                if model_configs['pooling_layers_config'][layer_idx] is not None:
                    pool_InterValues = forward_getInterValues_pooling_layer(
                        X=current_input,
                        pool_type=model_configs['pooling_layers_config'][layer_idx]['pool_type'],
                        pool_shape=model_configs['pooling_layers_config'][layer_idx]['pool_shape'],
                        stride=model_configs['pooling_layers_config'][layer_idx]['stride']
                    )
                    pool_InterValues_list.append(pool_InterValues)
                    current_input = pool_InterValues["out"]
                else:
                    pool_InterValues_list.append(None)

        # FC forward pass
        flattened = current_input.reshape(current_input.shape[0], -1) # flatterned before sending to FC layers
        ZA_list = forward_getZA_FC_layers(flattened, fc_Wb_list)

        print(f"Backward of sample {i+1} to sample {i+batch_size+1} starts.")
        # If val, stop here and return val_acc
        if mode == 'val':
            val_acc = acc(ZA_list[-1][1], Y_batch)
            print(f"Val of sample {i+1} to sample {i+batch_size+1} completes.")
            return val_acc
        # If train, continue to backprop and params update
        else:
            A_final.append(ZA_list[-1][1])
            # FC backward propagate
            fc_dWdb_list, dA = backward_getGrad_FC_layers(
                X=flattened,
                Y=Y_batch,
                ZA_list=ZA_list,
                Wb_list=fc_Wb_list
                )
            
            # Conv + pooling backward propagate
            conv_dWdb_list = []
            dout = dA.T.reshape(current_input.shape) # reshape back dA before sending to conv layers
            for layer_idx in range(len(conv_Wb_list)-1, -1, -1):
                # Pool backward propagate if present
                if model_configs['pooling_layers_config']:
                    if pool_InterValues_list[layer_idx] != None:
                        dout = backward_getGrad_pooling_layer(
                            dout=dout,
                            InterValues=pool_InterValues_list[layer_idx]
                        )
                # Conv backward propagate
                dout, [dW, db] =backward_gerGrad_conv_layer(
                    dout=dout,
                    Wb=conv_Wb_list[layer_idx],
                    InterValues=conv_InterValues_list[layer_idx]
                )
                conv_dWdb_list.insert(0, [dW, db])

            # Update params
            conv_Wb_list, conv_optimizer_params = update_params_conv_layers(
                Wb_list=conv_dWdb_list,
                dWdb_list=conv_dWdb_list,
                learning_rate=train_configs['learning_rate'],
                optimizer=train_configs['optimizer'],
                optimizer_params=conv_optimizer_params
            )
            fc_Wb_list, fc_optimizer_params = update_params_FC_layers(
                Wb_list=fc_dWdb_list,
                dWdb_list=fc_dWdb_list,
                learning_rate=train_configs['learning_rate'],
                optimizer=train_configs['optimizer'],
                optimizer_params=fc_optimizer_params)
        print(f"Train of sample {i+1} to sample {i+batch_size+1} completes.")
    A_final_array = np.concatenate(A_final, axis=0)  # stack batches along the sample axis
    train_acc = acc(A_final_array, Y)
    return conv_Wb_list, fc_Wb_list, conv_optimizer_params, fc_optimizer_params, train_acc


def train(X_train: np.ndarray, Y_train: np.ndarray, X_val: np.ndarray, Y_val: np.ndarray, model_configs: Dict[str, Any], train_configs: Dict[str, Any]) -> Tuple[str, List[Dict[str, np.ndarray]], List[Dict[str, np.ndarray]], List[float], List[float], float]:
    """Train a convolutional neural network with fully connected layers using mini-batch gradient descent, early stopping, and record training and validation accuracy per epoch.

    Args:
        X_train (np.ndarray): Training input data of shape (sample_n, channels_n, height, width).
        Y_train (np.ndarray): Training labels of shape (sample_n, ).
        X_val (np.ndarray): Validation input data of shape (sample_n, channels_n, height, width).
        Y_val (np.ndarray): Validation labels of shape (sample_n, ).
        model_configs (Dict[str, Any]): Configuration dictionary for the model. Should contain:
            - 'name': Str of model name.
            - 'conv_layers_config': List of convolutional layer configurations (filter_n, filter_shape, stride, same_padding, pad_shape).
            - 'pooling_layers_config': List of pooling layer configurations (pool_type, pool_shape, stride) or None for layers without pooling.
            - 'fc_layers_config': List of fully connected layer configuration (hidden_layer1_neuron_n,...,hidden_layern_neuron_n).
        train_configs (Dict[str, Any]): Defaults to None. if mode is 'train', then training configuration should contain:
            - 'batch_n': Number of batches per epoch.
            - 'learning_rate': Learning rate for backprop.
            - 'max_epochs': maximum epoch times.
            - 'early_strop_acc': accuracy for early stopping.
            - 'optimizer': Optimizer type ('sgd', 'momentum', 'adam').

    Returns:
        Tuple containing:
            - model_name (str): Name of the model.
            - conv_Wb_list (List[Dict[str, np.ndarray]]): Trained convolutional layer weights and biases.
            - fc_Wb_list (List[Dict[str, np.ndarray]]): Trained fully connected layer weights and biases.
            - train_acc_list (List[float]): Training accuracy per epoch.
            - val_acc_list (List[float]): Validation accuracy per epoch.
            - time_cost (float): Total training time in seconds.
    """
    start_timing = time.time()

    # Initialize conv params
    conv_layers_dim = [[config['filter_n'], config['filter_shape'][0], config['filter_shape'][1]] for config in model_configs['conv_layers_config']]
    conv_Wb_list = init_params_conv_layers(
        input_channels_n=X_train.shape[1],
        conv_layers_dim=conv_layers_dim
        )

    # Calculate FC input tensor size by doing one conv + pooling forward pass
    current_input = X_train[:1]  # take one sample
    for layer_idx, conv_Wb in enumerate(conv_Wb_list):
        conv_InterValues = forward_getInterValues_conv_layer(
            X=current_input,
            Wb=conv_Wb,
            filter_shape=model_configs['conv_layers_config'][layer_idx]['filter_shape'],
            stride=model_configs['conv_layers_config'][layer_idx]['stride'],
            same_padding=model_configs['conv_layers_config'][layer_idx]['same_padding'],
            pad_shape=model_configs['conv_layers_config'][layer_idx]['pad_shape']
        )
        current_input = conv_InterValues["out_after_relu"]
        if model_configs['pooling_layers_config']:
            if model_configs['pooling_layers_config'][layer_idx] is not None:
                pool_InterValues = forward_getInterValues_pooling_layer(
                    X=current_input,
                    pool_type=model_configs['pooling_layers_config'][layer_idx]['pool_type'],
                    pool_shape=model_configs['pooling_layers_config'][layer_idx]['pool_shape'],
                    stride=model_configs['pooling_layers_config'][layer_idx]['stride']
                )
                current_input = pool_InterValues["out"]
    
    # Initialize fc params
    flattened = current_input.reshape(current_input.shape[0], -1)
    fc_Wb_list = init_params_FC_layers(
        input_dim=flattened.shape[1],
        labels_n=np.unique(np.concatenate([Y_train, Y_val])).size,
        hidden_layers_dim=model_configs['fc_layers_config']
        )

    # Initialize optimizer parameters
    conv_optimizer_params = init_params_optimizer(optimizer=train_configs['optimizer'])
    fc_optimizer_params = init_params_optimizer(optimizer=train_configs['optimizer'])

    # Loop epoches to train
    val_acc = 0
    epoch_n = 1
    train_acc_list = []
    val_acc_list = []
    
    print(f"Start training {model_configs['name']} with {len(conv_Wb_list)} conv layers and {len(fc_Wb_list)} FC layers:")
    print(f"Optimizer: {train_configs['optimizer']}, Learning rate: {train_configs['learning_rate']}, Max epoches: {train_configs['max_epochs']:}, Early stop accuracy: {train_configs['early_stop_acc']}.")

    while val_acc < train_configs['early_stop_acc'] and epoch_n < train_configs['max_epochs']:
        # Train one epoch
        conv_Wb_list, fc_Wb_list, conv_optimizer_params, fc_optimizer_params, train_acc = go_one_epoch(
            X=X_train,
            Y=Y_train,
            model_configs=model_configs,
            conv_Wb_list=conv_Wb_list,
            fc_Wb_list=fc_Wb_list,
            mode='train',
            train_configs=train_configs, 
            conv_optimizer_params=conv_optimizer_params,
            fc_optimizer_params=fc_optimizer_params
        )
        
        # Check val accuracy
        val_acc = go_one_epoch(
            X=X_val,
            Y=Y_val,
            model_configs=model_configs,
            conv_Wb_list=conv_Wb_list,
            fc_Wb_list=fc_Wb_list,
            mode='val'            
        )

        print(f"Epoch {epoch_n}: Train Acc = {train_acc:.4f}, Val Acc = {val_acc:.4f}.")
                
        epoch_n += 1
        train_acc_list.append(train_acc)
        val_acc_list.append(val_acc)
    
    time_cost = time.time()-start_timing
    hours, remainder = divmod(time_cost, 3600)
    minutes, seconds = divmod(remainder, 60)
    print(f"Training completed in {int(hours)}h:{int(minutes)}m:{seconds:.2f}s after {epoch_n} epochs.")
    
    return model_configs['name'], conv_Wb_list, fc_Wb_list, train_acc_list, val_acc_list, time_cost