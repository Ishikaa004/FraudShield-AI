
import pandas as pd
from pathlib import Path

# Get the main project folder
BASE_DIR = Path(__file__).resolve().parents[2]

# Dataset paths
RAW_DATA_PATH = BASE_DIR / "data" / "raw" / "creditcard.csv"

TRAIN_DATA_PATH = BASE_DIR / "data" / "processed" / "train.csv"

TEST_DATA_PATH = BASE_DIR / "data" / "processed" / "test.csv"


def load_raw_data():
    """Load the original credit card dataset."""

    data = pd.read_csv(RAW_DATA_PATH)

    return data


def load_train_data():
    """Load the processed training dataset."""

    data = pd.read_csv(TRAIN_DATA_PATH)

    return data


def load_test_data():
    """Load the processed testing dataset."""

    data = pd.read_csv(TEST_DATA_PATH)

    return data
