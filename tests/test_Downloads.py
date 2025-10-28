import pytest
import sys
import pandas as pd
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))

from F_Dataset_Downloader import Dataset_Downloader

@pytest.fixture
def downloader():
    return Dataset_Downloader()

def test_datasets_dir(downloader):
    datasets_path = Path(__file__).resolve().parent.parent / "datasets"
    assert datasets_path.exists() and datasets_path.is_dir()

def test_download_mnist(downloader: Dataset_Downloader):
	train_path, test_path = downloader.download_mnist()
	assert train_path.exists() and test_path.exists()
	train_df = pd.read_csv(train_path)
	test_df = pd.read_csv(test_path)
	assert "label" in train_df.columns
	assert "label" in test_df.columns
	assert train_df.shape[0] > 0
	assert test_df.shape[0] > 0

def test_download_fashion_mnist(downloader: Dataset_Downloader):
	train_path, test_path = downloader.download_fashion_mnist()
	assert train_path.exists() and test_path.exists()
	train_df = pd.read_csv(train_path)
	test_df = pd.read_csv(test_path)
	assert "label" in train_df.columns
	assert "label" in test_df.columns
	assert train_df.shape[0] > 0
	assert test_df.shape[0] > 0

def test_download_cifar10(downloader: Dataset_Downloader):
	train_path, test_path = downloader.download_cifar10()
	assert train_path.exists() and test_path.exists()
	train_df = pd.read_csv(train_path)
	test_df = pd.read_csv(test_path)
	assert "label" in train_df.columns
	assert "label" in test_df.columns
	assert train_df.shape[0] > 0
	assert test_df.shape[0] > 0

def test_download_glass_identification(downloader: Dataset_Downloader):
	train_path, test_path = downloader.download_glass_identification()
	assert train_path.exists() and test_path.exists()
	train_df = pd.read_csv(train_path)
	test_df = pd.read_csv(test_path)
	assert "label" in train_df.columns
	assert "label" in test_df.columns
	assert train_df.shape[0] > 0
	assert test_df.shape[0] > 0
