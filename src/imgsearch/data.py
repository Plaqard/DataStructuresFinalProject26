"""Step 3: load CIFAR-10, turn each image into a feature vector, save as .npy.

CIFAR-10: 60,000 colour images, 32x32 pixels, 10 classes.
The "python version" is 6 pickle files (data_batch_1..5 and test_batch),
each holding 10,000 images.

Fill in every TODO.
"""
import os
import pickle
import tarfile
import urllib.request

import numpy as np

CIFAR_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
CIFAR_CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
                 "dog", "frog", "horse", "ship", "truck"]
BATCH_FILES = [f"data_batch_{i}" for i in range(1, 6)] + ["test_batch"]


# ---------- 1. download (already written: it's plumbing, not data structures) ----------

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


# ---------- 2. load ----------

def load_batch(path):
    """Load one batch file. Returns (images, labels).

    images: uint8 array of shape (10000, 32, 32, 3)
    labels: int array of shape (10000,)

    The pickle holds a dict with BYTES keys:
        d[b"data"]   -> uint8 array (10000, 3072)
                        each row = 1024 red values, then 1024 green, then 1024 blue
        d[b"labels"] -> list of 10000 ints (0-9)

    Hints:
      with open(path, "rb") as f:
          d = pickle.load(f, encoding="bytes")
      reshape each row to (3, 32, 32): channel, row, column
      then .transpose(0, 2, 3, 1) to get (N, 32, 32, 3): matplotlib wants colour last
    """
    # TODO
    raise NotImplementedError


def load_cifar10(folder, max_images=None):
    """Load every batch in BATCH_FILES and join them. Returns (images, labels).

    If max_images is given, return only the first max_images.
    Hint: collect the arrays in lists, then np.concatenate.
    """
    # TODO
    raise NotImplementedError


# ---------- 3. features ----------

def color_histogram(images, bins=8):
    """Turn images (N, 32, 32, 3) into features (N, bins**3), each row summing to 1.

    With bins=8 that is 8*8*8 = 512 numbers per image.

    Idea: every pixel has (r, g, b) in 0..255.
      1. Put each channel into one of `bins` buckets:  bucket = value * bins // 256
         (convert to int32 first, or value * 8 overflows uint8!)
      2. Combine the 3 buckets into one bin number 0..511:
             code = (r_bucket * bins + g_bucket) * bins + b_bucket
      3. For each image, count how many pixels land in each of the 512 bins.
      4. Divide each row by its total (1024 pixels) so it sums to 1.

    Step 3 hint (simple version): loop over images and use
        np.bincount(codes_of_one_image.ravel(), minlength=bins**3)
    A loop of 50,000 bincount calls is fine (a few seconds).
    """
    # TODO
    raise NotImplementedError


# ---------- 4. save / load the prepared files ----------

def prepare(data_dir="data", max_images=None):
    """Run once: download, load, compute features, save 3 .npy files in data_dir.

    Save: features.npy, labels.npy, images.npy (with np.save)
    Return (features, labels, images).
    """
    # TODO: call download_cifar10, load_cifar10, color_histogram, then np.save x3
    raise NotImplementedError


def load_prepared(data_dir="data"):
    """Load the 3 files prepare() saved. Returns (features, labels, images)."""
    # TODO: np.load x3
    raise NotImplementedError


# ---------- 5. fake data for tests ----------

def synthetic_dataset(n=1000, dim=512, n_clusters=10, spread=0.3, seed=0):
    """Random vectors in clusters, standing in for real image features.

    Returns (features (n, dim) float32, labels (n,) = cluster number).

    Hints:
      rng = np.random.default_rng(seed)     # same output every run
      centers = rng.standard_normal((n_clusters, dim))
      labels  = rng.integers(0, n_clusters, n)
      features = centers[labels] + spread * rng.standard_normal((n, dim))
    Points in the same cluster are close together, so a correct search
    should return neighbours with the same label.
    """
    # TODO
    raise NotImplementedError
