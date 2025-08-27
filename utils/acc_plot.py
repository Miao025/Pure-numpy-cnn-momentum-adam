import matplotlib as plt
from typing import List

def plot_accs_by_epoch(model_name_list: List[str], acc_lists: List[List[float]], time_cost_list: List[float]) -> None:
    """Plot the accuracy-by-epoch curve for multiple models to compare their performance.

    Args:
        model_name_list (List[str]): List of model names for labeling the curves.
        acc_lists (List[List[float]]): List of accuracy list, where each inner list contains accuracy values per epoch for a model.
        time_cost_list (List[float]): List of training times for each model.

    Returns:
        None: Displays the plot using matplotlib.

    """
    plt.figure(figsize=(10, 6))

    for model_name, acc_list, time_cost in zip(model_name_list, acc_lists, time_cost_list):
        plt.plot(acc_list, label=f'Model: {model_name}, time: {time_cost}')

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Model Performances")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()