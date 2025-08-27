
# CNN with momentum and Adam optimizer: Pure NumPy Implementation

This project demonstrates a **pure NumPy implementation** of convolutional neural networks (CNNs). Both the forward pass and backpropagation are coded from scratch using only NumPy, with no deep learning frameworks. The project also features custom implementations of the **Momentum** and **Adam** optimizers, allowing to train in **mini-batches** and multi epoches with early stopping. A simple CNN architecture is tested on a subset of tiny-ImageNet-200 dataset, and the performance curve is plotted for check.

## Features

- Pure NumPy for all CNN operations (forward and backward pass)
- Default model configs include He initialization, ReLU, Softmax, Categorical Cross-Entropy loss
- Optional training configs include **Mini-batch SGD**, **Momentum**, and **Adam** optimizers
- Modular code for easy experimentation
- Training/validation accuracy-by-epoch plotting for comparison


## Project Structure

```
├── ImageNet200_test.ipynb
├── tiny-imagenet-200_subset/
│   ├── wnids.txt
│   ├── words.txt
│   ├── train/
│   └── val/
├── utils/
│   ├── data_loader.py
│   ├── forward_pass.py
│   ├── back_prop.py
│   ├── update_params.py
│   ├── train_val.py
│   └── acc_plot.py
└── requirements.txt
```

## Dataset

This project uses a **subset of the Tiny ImageNet-200 dataset**. The subset is located in the `tiny-imagenet-200_subset/` directory and contains:

- A selection of 8 classes (out of the original 200) for faster experimentation and reduced computational requirements.
- Each class contains its own training images in `train/<class_id>/images/` and validation images in `val/images/`.
- The files `wnids.txt` and `words.txt` provide class IDs and human-readable class names.
- The validation set is annotated in `val/val_annotations.txt`.


## Installation

1. **Clone the repository:**
   ```sh
   git clone https://github.com/Miao025/Pure-numpy-cnn-momentum-adam
   cd Pure-numpy-cnn-momentum-adam
   ```

2. **Create and activate a virtual environment:**
   ```sh
   conda create --name <your-env>
   conda activate <your-env>
   ```

3. **Install dependencies:**
   ```sh
   pip install -r requirements.txt
   ```

## Usage

1. **Run the Notebook**

    Open `ImageNet200_test.ipynb` Jupyter Notebook. Run all cells to train the a simple CNNs model. The notebook will plot validation accuracy-by-epoch curves for the model.

2. **Customized Experiment**

    You can modify model configurations in the notebook to try different architectures or training settings.

## Notes

- Training is CPU-based and may be slow due to the pure NumPy implementation.
- All core deep learning operations and optimizers are implemented from scratch for educational purposes.

## Contributor

Miao

## References
- [CNNs introduction](https://www.ibm.com/think/topics/convolutional-neural-networks)
- [He Initialization](https://www.analyticsvidhya.com/blog/2021/05/how-to-initialize-weights-in-neural-networks/)
- [Momentum Optimizer](https://www.geeksforgeeks.org/machine-learning/ml-momentum-based-gradient-optimizer-introduction/)
- [Adam Optimizer](https://www.geeksforgeeks.org/deep-learning/adam-optimizer/)
- [Stochastic Gradient Descent (SGD)](https://mohitmishra786687.medium.com/stochastic-gradient-descent-a-basic-explanation-cbddc63f08e0)
- [Tiny ImageNet 200](https://www.openml.org/search?type=data&sort=version&status=any&order=asc&exact_name=tiny-imagenet-200)