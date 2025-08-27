import numpy as np
from typing import List, Dict, Tuple, Union, Literal

def init_params_optimizer(optimizer: Literal['momentum', 'adam'], beta: float = 0.9, beta1: float = 0.9, beta2: float = 0.999, epsilon: float = 1e-8) -> Dict[str, float | Dict | int]:
    """Initialize optimizer parameters for momentum or Adam optimizer.

    Args:
        optimizer (Literal['momentum', 'adam']): Type of optimizer to initialize.
        beta (float, optional): Momentum parameter for momentum optimizer. Defaults to 0.9.
        beta1 (float, optional): First moment decay rate for Adam optimizer. Defaults to 0.9.
        beta2 (float, optional): Second moment decay rate for Adam optimizer. Defaults to 0.999.
        epsilon (float, optional): Small constant for numerical stability in Adam optimizer. Defaults to 1e-8.

    Returns:
        Dict[str, float | Dict | int]:
            Dictionary containing initialized optimizer parameters.
            - For momentum: {'beta': float, 'velocities': dict}.
            - For Adam: {'beta1': float, 'beta2': float, 'epsilon': float, 'velocities': dict, 'squared_gradients': dict, 'time_step': int}.

    """
    if optimizer == 'momentum':
        return {'beta': beta, 'velocities': {}}
    elif optimizer == 'adam':
        return {'beta1': beta1, 'beta2': beta2, 'epsilon': epsilon, 'velocities': {}, 'squared_gradients': {}, 'time_step': 1}
    

def update_params_conv_layers(Wb_list: List[List[np.ndarray]], dWdb_list: List[List[np.ndarray]], learning_rate: float, optimizer: Literal['sgd', 'momentum', 'adam'] = 'sgd', optimizer_params: Dict[str, float | Dict[str, List[List[np.ndarray]]]] | None = None) -> Tuple[List[List[np.ndarray]], Dict[str, float | Dict[str, List[List[np.ndarray]]]] | None]:
    """Update parameters for convolutional layers using specified optimizer.

    Args:
        Wb_list (List[List[np.ndarray]]):
            Current weights and biases for each conv layer.
            Specifically, it is [Wb_conv_layer1,...,Wb_conv_layern] where each Wb_conv_layer is [W, b] with W.shape = (filter_n, channels_n, filter_h, filter_w), b.shape = (filter_n,).
        dWdb_list (List[List[np.ndarray]]):
            Gradients for weights and biases for each conv layer.
            Specifically, it is [dWdb_conv_layer1,...,dWdb_conv_layern] where each dWdb_conv_layer is [dW, db] with same shapes as corresponding W and b.
        learning_rate (float): Learning rate for parameter updates.
        optimizer (Literal['sgd', 'momentum', 'adam'], optional): Optimizer type. Defaults to 'sgd'.
        optimizer_params (Dict[str, float | Dict[str, List[List[np.ndarray]]]] | None):
            Optimizer-specific parameters. Defaults to None for sgd.
            - For momentum: {'beta': float, 'velocities': dict}.
            - For adam: {'beta1': float, 'beta2': float, 'epsilon': float, 'velocities': dict, 'squared_gradients': dict, 'time_step': int}.
    Returns:
        Tuple[List[List[np.ndarray]], Dict[str, float | Dict[str, List[List[np.ndarray]]]] | None]: Updated weights and biases for each conv layer with same structure as input Wb_list, none if sgd.
            
    """
    updated_Wb_list = []
    
    for layer_idx, (Wb, dWdb) in enumerate(zip(Wb_list, dWdb_list)):
        W, b = Wb
        dW, db = dWdb
        
        if optimizer == 'sgd':
            updated_W = W - learning_rate*dW
            updated_b = b - learning_rate*db
            
        elif optimizer == 'momentum':
            beta, velocities = optimizer_params['beta'], optimizer_params['velocities']
            
            # Initialize velocities for the first update
            if layer_idx not in velocities:
                velocities[layer_idx] = [np.zeros_like(W), np.zeros_like(b)]
            
            # Update velocities
            velocities[layer_idx][0] = beta*velocities[layer_idx][0] + (1 - beta)*dW
            velocities[layer_idx][1] = beta*velocities[layer_idx][1] + (1 - beta)*db
            
            # Update parameters
            updated_W = W-learning_rate*velocities[layer_idx][0]
            updated_b = b-learning_rate*velocities[layer_idx][1]
            
        elif optimizer == 'adam':
            beta1, beta2, epsilon, velocities, squared_gradients, time_step = optimizer_params['beta1'], optimizer_params['beta2'], optimizer_params['epsilon'], optimizer_params['velocities'], optimizer_params['squared_gradients'], optimizer_params['time_step']
            
            # Initialize moments for the first update
            if layer_idx not in velocities:
                velocities[layer_idx] = [np.zeros_like(W), np.zeros_like(b)]
                squared_gradients[layer_idx] = [np.zeros_like(W), np.zeros_like(b)]
            
            # Update biased first moment estimate
            velocities[layer_idx][0] = beta1*velocities[layer_idx][0] + (1 - beta1)*dW
            velocities[layer_idx][1] = beta1*velocities[layer_idx][1] + (1 - beta1)*db
            
            # Update biased second raw moment estimate
            squared_gradients[layer_idx][0] = beta2*squared_gradients[layer_idx][0] + (1 - beta2)*(dW**2)
            squared_gradients[layer_idx][1] = beta2*squared_gradients[layer_idx][1] + (1 - beta2)*(db**2)
            
            # calculate bias-corrected first moment estimate
            m_corrected_W = velocities[layer_idx][0] / (1 - beta1 ** time_step)
            m_corrected_b = velocities[layer_idx][1] / (1 - beta1 ** time_step)
            
            # calculate bias-corrected second raw moment estimate
            v_corrected_W = squared_gradients[layer_idx][0] / (1 - beta2 ** time_step)
            v_corrected_b = squared_gradients[layer_idx][1] / (1 - beta2 ** time_step)
            
            # Update parameters
            updated_W = W - learning_rate * m_corrected_W / (np.sqrt(v_corrected_W) + epsilon)
            updated_b = b - learning_rate * m_corrected_b / (np.sqrt(v_corrected_b) + epsilon)

        updated_Wb_list.append([updated_W, updated_b])

    # Update optimizer_params for optimizers
    if optimizer != 'sgd':
        optimizer_params['velocities'] = velocities
        if optimizer == 'adam':
            optimizer_params['squared_gradients'] = squared_gradients
            optimizer_params['time_step'] += 1 # bias correction for Adam optimizer
    
    return updated_Wb_list, optimizer_params


def update_params_FC_layers(Wb_list: List[List[np.ndarray]], dWdb_list: List[List[np.ndarray]], learning_rate: float, optimizer: Literal['sgd', 'momentum', 'adam'] = 'sgd', optimizer_params: Dict[str, float | Dict[str, List[List[np.ndarray]]]] | None = None) -> Tuple[List[List[np.ndarray]], Dict[str, float | Dict[str, List[List[np.ndarray]]]] | None]:
    """Update parameters for fully connected layers using specified optimizer.

    Args:
        Wb_list (List[List[np.ndarray]]):
            Current weights and biases for each FC layer.
            Specifically, it is [Wb_hidden_layer_1, Wb_hidden_layer2,...,Wb_output_layer] where each Wb is [W, b].
        dWdb_list (List[List[np.ndarray]]):
            Gradients for weights and biases for each FC layer.
            Specifically, it is [dWdb_hidden_layer1, dWdb_hidden_layer2,...,dWdb_output_layer] where each dWdb is [dW, db] with same shapes as corresponding W and b.
        learning_rate (float): Learning rate for parameter updates.
        optimizer (Literal['sgd', 'momentum', 'adam'], optional): Optimizer type. Defaults to 'sgd'.
        optimizer_params (Dict[str, float | Dict[str, List[List[np.ndarray]]]] | None):
            Optimizer-specific parameters. Defaults to None for sgd.
            - For momentum: {'beta': float, 'velocities': dict}.
            - For adam: {'beta1': float, 'beta2': float, 'epsilon': float, 'velocities': dict, 'squared_gradients': dict, 'time_step': int}.

    Returns:
        Tuple[List[List[np.ndarray]], Dict[str, float | Dict[str, List[List[np.ndarray]]]] | None]: Updated weights and biases for each FC layer with same structure as input Wb_list, none if sgd.

    """
    updated_Wb_list = []
    
    for layer_idx, (Wb, dWdb) in enumerate(zip(Wb_list, dWdb_list)):
        W, b = Wb
        dW, db = dWdb
        
        if optimizer == 'sgd':
            updated_W = W - learning_rate*dW
            updated_b = b - learning_rate*db
            
        elif optimizer == 'momentum':
            beta, velocities = optimizer_params['beta'], optimizer_params['velocities']
            
            # Initialize velocities for the first update
            if layer_idx not in velocities:
                velocities[layer_idx] = [np.zeros_like(W), np.zeros_like(b)]
            
            # Update velocities
            velocities[layer_idx][0] = beta*velocities[layer_idx][0] + (1 - beta)*dW
            velocities[layer_idx][1] = beta*velocities[layer_idx][1] + (1 - beta)*db
            
            # Update parameters
            updated_W = W - learning_rate*velocities[layer_idx][0]
            updated_b = b - learning_rate*velocities[layer_idx][1]
            
        elif optimizer == 'adam':
            beta1, beta2, epsilon, velocities, squared_gradients, time_step = optimizer_params['beta1'], optimizer_params['beta2'], optimizer_params['epsilon'], optimizer_params['velocities'], optimizer_params['squared_gradients'], optimizer_params['time_step']
            
            # Initialize moments for the first update
            if layer_idx not in velocities:
                velocities[layer_idx] = [np.zeros_like(W), np.zeros_like(b)]
                squared_gradients[layer_idx] = [np.zeros_like(W), np.zeros_like(b)]
            
            # Update biased first moment estimate
            velocities[layer_idx][0] = beta1*velocities[layer_idx][0] + (1 - beta1)*dW
            velocities[layer_idx][1] = beta1*velocities[layer_idx][1] + (1 - beta1)*db
            
            # Update biased second raw moment estimate
            squared_gradients[layer_idx][0] = beta2*squared_gradients[layer_idx][0] + (1 - beta2)*(dW**2)
            squared_gradients[layer_idx][1] = beta2*squared_gradients[layer_idx][1] + (1 - beta2)*(db**2)
            
            # Calculate bias-corrected first moment estimate
            m_corrected_W = velocities[layer_idx][0] / (1 - beta1**time_step)
            m_corrected_b = velocities[layer_idx][1] / (1 - beta1**time_step)
            
            # Calculate bias-corrected second raw moment estimate
            v_corrected_W = squared_gradients[layer_idx][0] / (1 - beta2**time_step)
            v_corrected_b = squared_gradients[layer_idx][1] / (1 - beta2**time_step)
            
            # Update parameters
            updated_W = W - learning_rate*m_corrected_W / (np.sqrt(v_corrected_W) + epsilon)
            updated_b = b - learning_rate*m_corrected_b / (np.sqrt(v_corrected_b) + epsilon)
        
        updated_Wb_list.append([updated_W, updated_b])
    
    # Update optimizer_params for optimizers
    if optimizer != 'sgd':
        optimizer_params['velocities'] = velocities
        if optimizer == 'adam':
            optimizer_params['squared_gradients'] = squared_gradients
            optimizer_params['time_step'] += 1 # bias correction for Adam optimizer
    
    return updated_Wb_list, optimizer_params