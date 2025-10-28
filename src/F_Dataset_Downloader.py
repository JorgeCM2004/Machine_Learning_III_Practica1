from pathlib import Path
import kagglehub
import pandas as pd
import shutil
from sklearn.model_selection import train_test_split


class Dataset_Downloader:
    def __init__(self):
        self.root_path = Path(__file__).resolve().parent.parent
        self.datasets_path = self.root_path / "datasets"
        self.datasets_path.mkdir(exist_ok=True)

    def download_mnist(self) -> tuple[Path, Path]:
        path = Path(kagglehub.dataset_download("oddrationale/mnist-in-csv"))
        train_df = pd.read_csv(path / "mnist_train.csv")
        test_df = pd.read_csv(path / "mnist_test.csv")
        columns_train = ["label"] + [f"pixel{i}" for i in range(1, train_df.shape[1])]
        columns_test = ["label"] + [f"pixel{i}" for i in range(1, test_df.shape[1])]
        train_df.columns = columns_train
        test_df.columns = columns_test
        out_dir = self.datasets_path / "mnist"
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True, exist_ok=False)
        train_path = out_dir / "mnist_train.csv"
        test_path = out_dir / "mnist_test.csv"
        train_df.to_csv(train_path, index=False)
        test_df.to_csv(test_path, index=False)
        return train_path.resolve(), test_path.resolve()

    def download_fashion_mnist(self):
        path = Path(kagglehub.dataset_download("zalando-research/fashionmnist"))
        train_df = pd.read_csv(path / "fashion-mnist_train.csv")
        test_df = pd.read_csv(path / "fashion-mnist_test.csv")
        columns_train = ["label"] + [f"pixel{i}" for i in range(1, train_df.shape[1])]
        columns_test = ["label"] + [f"pixel{i}" for i in range(1, test_df.shape[1])]
        train_df.columns = columns_train
        test_df.columns = columns_test
        out_dir = self.datasets_path / "fashion_mnist"
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True, exist_ok=False)
        train_path = out_dir / "fashion_mnist_train.csv"
        test_path = out_dir / "fashion_mnist_test.csv"
        train_df.to_csv(train_path, index=False)
        test_df.to_csv(test_path, index=False)
        return train_path.resolve(), test_path.resolve()

    def download_cifar10(self):
        path = Path(kagglehub.dataset_download("fedesoriano/cifar10-python-in-csv"))
        train_df = pd.read_csv(path / "train.csv")
        test_df = pd.read_csv(path / "test.csv")
        reordered_columns_train = ['label'] + [col for col in train_df.columns if col != 'label']
        train_df = train_df[reordered_columns_train]
        test_df.insert(0, 'label', -1)
        columns_train = ["label"] + [f"pixel{i}" for i in range(1, train_df.shape[1])]
        columns_test = ["label"] + [f"pixel{i}" for i in range(1, test_df.shape[1])]
        train_df.columns = columns_train
        test_df.columns = columns_test
        out_dir = self.datasets_path / "cifar10"
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True, exist_ok=False)
        train_path = out_dir / "cifar10_train.csv"
        test_path = out_dir / "cifar10_test.csv"
        train_df.to_csv(train_path, index=False)
        test_df.to_csv(test_path, index=False)
        return train_path.resolve(), test_path.resolve()

    def download_glass_identification(self):
        path = Path(kagglehub.dataset_download("uciml/glass"))
        raw_df = pd.read_csv(path / "glass.csv")
        raw_df = raw_df.rename(columns={"Type": "label"})
        columns = ['label'] + [col for col in raw_df.columns if col != 'label']
        raw_df = raw_df[columns]
        train_df, test_df = train_test_split(raw_df, test_size=0.2, random_state=42)
        out_dir = self.datasets_path / "glass_identification"
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True, exist_ok=False)
        train_path = out_dir / "glass_identification_train.csv"
        test_path = out_dir / "glass_identification_test.csv"
        train_df.to_csv(train_path, index=False)
        test_df.to_csv(test_path, index=False)
        return train_path.resolve(), test_path.resolve()
