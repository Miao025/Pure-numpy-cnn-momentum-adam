import os
import numpy as np
from PIL import Image
from typing import Literal, Tuple

def load_tiny_imagenet(data_dir: str, split: Literal['train', 'val'], normalizeX: bool, mean: list[Tuple[float, float, float]] = None, std: list[Tuple[float, float, float]] = None) -> Tuple[np.ndarray, np.ndarray]: 
    """
    Load tiny-imageNet-2000 dataset as NumPy arrays.

    Args:
        data_dir (str): Root path to tiny-imagenet-200 folder.
        split (str): 'train' or 'val'.
        normalizeX (bool): Wheather to normalize X.
        mean (list[Tuple[float, float, float]]): Customize the mean values of RGB for normalization. Deafaults to None.
        std (list[Tuple[float, float, float]]): Customize the std values of RGB for normalization. Deafaults to None.
    Returns:
        X (np.ndarray): Images, shape (samples_n, 3, 64, 64), dtype=np.uint8 if not normalized or np.float64 if normalized.
        y (np.ndarray): Labels, shape (samples_n,), dtype=np.int32.
    """

    # Load class IDs (WordNet IDs)
    wnids_path = os.path.join(data_dir, "wnids.txt")
    with open(wnids_path, "r") as f:
        wnids = [line.strip() for line in f]
    wnids_to_class = {wnid: i for i, wnid in enumerate(wnids)} # get a dict of class numbers like {"n01443537": 0, "n01629819": 1, ..., "n02138441": 199}

    # Get images and labels lists
    images = []
    labels = []

    if split == 'train':
        train_dir = os.path.join(data_dir, "train")
        # Loop to get into each class's subfolder
        for wnid in os.listdir(train_dir):
            wnid_dir = os.path.join(train_dir, wnid, "images")
            if not os.path.isdir(wnid_dir):
                continue
            label = wnids_to_class[wnid]
            for img_file in os.listdir(wnid_dir):
                img_path = os.path.join(wnid_dir, img_file)
                img = Image.open(img_path).convert("RGB").resize((64, 64)) # ensure each pic is RGB channels and size of (64, 64)
                images.append(np.array(img, dtype=np.uint8)) # load original RGB values [0, 255]
                labels.append(label)

    elif split == 'val':
        val_dir = os.path.join(data_dir, "val")
        ann_file = os.path.join(val_dir, "val_annotations.txt")
        # Load mapping: filename to class number
        val_labels = {}
        with open(ann_file, "r") as f:
            for line in f:
                parts = line.strip().split("\t")
                filename, wnid = parts[0], parts[1] # read the first two parts like val_0.JPEG n03444034
                val_labels[filename] = wnids_to_class[wnid] # get val_x.JPEG's class number
        # Open each pic and store RGB values
        img_dir = os.path.join(val_dir, "images")
        for filename in os.listdir(img_dir):
            img_path = os.path.join(img_dir, filename)
            img = Image.open(img_path).convert("RGB").resize((64, 64))
            images.append(np.array(img, dtype=np.uint8))
            labels.append(val_labels[filename])

    X = np.stack(images)
    X = np.transpose(X, (0, 3, 1, 2)) # ensure each Input tensor of shape (sample_n, channels_n, height, width)
    if normalizeX == True:
        X = X.astype(np.float64)/255.0 # common normalize to [0,1]
        if mean is not None and std is not None:
            mean = np.array(mean).reshape(1, 3, 1, 1) # reshape to ensure per-channel normalization across all samples
            std = np.array(std).reshape(1, 3, 1, 1)
            X = (X-mean)/std

    Y = np.array(labels, dtype=np.int32)

    return X, Y