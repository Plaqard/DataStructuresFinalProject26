"""Load CIFAR-10, turn each image into a feature vector, save as .npy"""
import os
import pickle
import tarfile
import urllib.request

import numpy as np

CIFAR_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
CIFAR_CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
                 "dog", "frog", "horse", "ship", "truck"]
BATCH_FILES = [f"data_batch_{i}" for i in range(1, 6)] + ["test_batch"]


def download_cifar10(data_dir="data"):
    """Download and extract CIFAR-10 once. Returns the folder with the batch files."""
    os.makedirs(data_dir, exist_ok=True)
    folder = os.path.join(data_dir, "cifar-10-batches-py")
    if os.path.isdir(folder):
        return folder                       # already there
    archive = os.path.join(data_dir, "cifar-10-python.tar.gz")
    if not os.path.exists(archive):
        print("Downloading CIFAR-10 (~163 MB)...")
        urllib.request.urlretrieve(CIFAR_URL, archive)
    with tarfile.open(archive) as tar:
        tar.extractall(data_dir, filter="data")
    return folder


def load_batch(path):
    """Load one batch file. Returns (images, labels).

    images: uint8 array of shape (10000, 32, 32, 3)
    labels: int array of shape (10000,)

    The pickle holds a dict with BYTES keys:
        d[b"data"]   -> uint8 array (10000, 3072)
                        each row = 1024 red values, then 1024 green, then 1024 blue
        d[b"labels"] -> list of 10000 ints (0-9)
    """
    with open(path, "rb") as f:
        d = pickle.load(f, encoding="bytes")
    images = d[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    labels = np.array(d[b"labels"])
    return images, labels

def load_cifar10(folder, max_images=None):
    """Load every batch in BATCH_FILES and join them. Returns (images, labels)"""
    all_imgs, all_labels = [], []
    for name in BATCH_FILES:
        imgs, labels = load_batch(os.path.join(folder, name))
        all_imgs.append(imgs)
        all_labels.append(labels)
    images = np.concatenate(all_imgs)
    labels = np.concatenate(all_labels)
    if max_images is not None:
        images, labels = images[:max_images], labels[:max_images]
    return images, labels


def color_histogram(images, bins=8):
    """Turn images (N, 32, 32, 3) into features (N, bins**3), each row summing to 1"""
    q = images.astype(np.int32) * bins // 256
    codes = (q[..., 0] * bins + q[..., 1]) * bins + q[..., 2]
    n_bins = bins**3
    hist = np.zeros((len(images), n_bins), dtype=np.float32)
    for i in range(len(images)):
        hist[i] = np.bincount(codes[i].ravel(), minlength=n_bins)
    return hist/hist.sum(axis=1, keepdims=True)

def prepare(data_dir="data", max_images=None):
    folder = download_cifar10(data_dir)
    images, labels = load_cifar10(folder, max_images)
    features = color_histogram(images)
    np.save(os.path.join(data_dir, "features.npy"), features)
    np.save(os.path.join(data_dir, "labels.npy"), labels)
    np.save(os.path.join(data_dir, "images.npy"), images)
    return features, labels, images

def load_prepared(data_dir="data"):
    features = np.load(os.path.join(data_dir, "features.npy"))
    labels = np.load(os.path.join(data_dir, "labels.npy"))
    images = np.load(os.path.join(data_dir, "images.npy"))
    return features, labels, images

def synthetic_dataset(n=1000, dim=512, n_clusters=10, spread=0.3, seed=0):
    """Random vectors in clusters, standing in for real image features"""
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((n_clusters, dim))
    labels = rng.integers(0, n_clusters, n)
    features = centers[labels] + spread * rng.standard_normal((n,dim))
    return features.astype(np.float32), labels
