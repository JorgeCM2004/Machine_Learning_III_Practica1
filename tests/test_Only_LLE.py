import pytest
import sys
from pathlib import Path
from sklearn.preprocessing import MinMaxScaler
from sklearn.manifold import trustworthiness, LocallyLinearEmbedding

sys.path.append(str(Path(__file__).resolve().parent.parent))
sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))

from F_Dataset_Downloader import Dataset_Downloader
from F_Mixed_Manifold_Detector import Mixed_Manifold_Detector
from F_Visualization_Manager import Visualization_Manager
from F_Model_Tester import Model_Tester

technique_name = "LLE"
file_name = "test_only_LLE"

@pytest.mark.mnist
def test_mnist(max_muestras_train, max_muestras_test):
	tester = Model_Tester()
	dataset_name = "mnist"
	train_path = Path("datasets") / dataset_name / f"{dataset_name}_train.csv"
	test_path = Path("datasets") / dataset_name / f"{dataset_name}_test.csv"

	if not (train_path.exists() and test_path.exists()):
		downloader = Dataset_Downloader()
		train_path, test_path = downloader.download_mnist()

	x_train, y_train = tester.sample(train_path, max_muestras_train)
	x_test, y_test = tester.sample(test_path, max_muestras_test)

	scaler = MinMaxScaler()
	x_train = scaler.fit_transform(x_train)
	x_test = scaler.transform(x_test)
	data_dim = x_train.shape[1]

	detector = Mixed_Manifold_Detector(
		autoencoder=None,
		manifold_alg=LocallyLinearEmbedding(n_components=2),
		data_dimension=data_dim,
		only_manifold=True
	)

	tester.set_model(detector)

	train_results, time_train = tester.fit_transform(x_train)
	test_results, time_test = tester.transform(x_test)

	visualizer = Visualization_Manager()
	visualizer.save(train_results, y_train, file_name, dataset_name, "train")
	visualizer.save(test_results, y_test, file_name, dataset_name, "test")

	results = trustworthiness(x_test, test_results, n_neighbors=5)

	results_dir = Path("output") / file_name
	results_dir.mkdir(parents=True, exist_ok=True)
	results_file_path = results_dir / f"{dataset_name}.txt"

	if results_file_path.exists():
		results_file_path.unlink()

	with open(results_file_path, "w") as file:
		file.write(f"{dataset_name}\n")
		file.write(f"{technique_name}\n")
		file.write(f"{time_train}\n")
		file.write(f"{time_test}\n")
		file.write(f"{results}\n")

@pytest.mark.fashion_mnist
def test_fashion_mnist(max_muestras_train, max_muestras_test):
	tester = Model_Tester()
	dataset_name = "fashion_mnist"
	train_path = Path("datasets") / dataset_name / f"{dataset_name}_train.csv"
	test_path = Path("datasets") / dataset_name / f"{dataset_name}_test.csv"

	if not (train_path.exists() and test_path.exists()):
		downloader = Dataset_Downloader()
		train_path, test_path = downloader.download_fashion_mnist()

	x_train, y_train = tester.sample(train_path, max_muestras_train)
	x_test, y_test = tester.sample(test_path, max_muestras_test)

	scaler = MinMaxScaler()
	x_train = scaler.fit_transform(x_train)
	x_test = scaler.transform(x_test)
	data_dim = x_train.shape[1]

	detector = Mixed_Manifold_Detector(
		autoencoder=None,
		manifold_alg=LocallyLinearEmbedding(n_components=2),
		data_dimension=data_dim,
		only_manifold=True
	)

	tester.set_model(detector)

	train_results, time_train = tester.fit_transform(x_train)
	test_results, time_test = tester.transform(x_test)

	visualizer = Visualization_Manager()
	visualizer.save(train_results, y_train, file_name, dataset_name, "train")
	visualizer.save(test_results, y_test, file_name, dataset_name, "test")

	results = trustworthiness(x_test, test_results, n_neighbors=5)

	results_dir = Path("output") / file_name
	results_dir.mkdir(parents=True, exist_ok=True)
	results_file_path = results_dir / f"{dataset_name}.txt"

	if results_file_path.exists():
		results_file_path.unlink()

	with open(results_file_path, "w") as file:
		file.write(f"{dataset_name}\n")
		file.write(f"{technique_name}\n")
		file.write(f"{time_train}\n")
		file.write(f"{time_test}\n")
		file.write(f"{results}\n")

@pytest.mark.cifar10
def test_cifar10(max_muestras_train, max_muestras_test):
	tester = Model_Tester()
	dataset_name = "cifar10"
	train_path = Path("datasets") / dataset_name / f"{dataset_name}_train.csv"
	test_path = Path("datasets") / dataset_name / f"{dataset_name}_test.csv"

	if not (train_path.exists() and test_path.exists()):
		downloader = Dataset_Downloader()
		train_path, test_path = downloader.download_cifar10()

	x_train, y_train = tester.sample(train_path, max_muestras_train)
	x_test, y_test = tester.sample(test_path, max_muestras_test)

	scaler = MinMaxScaler()
	x_train = scaler.fit_transform(x_train)
	x_test = scaler.transform(x_test)
	data_dim = x_train.shape[1]

	detector = Mixed_Manifold_Detector(
		autoencoder=None,
		manifold_alg=LocallyLinearEmbedding(n_components=2),
		data_dimension=data_dim,
		only_manifold=True
	)

	tester.set_model(detector)

	train_results, time_train = tester.fit_transform(x_train)
	test_results, time_test = tester.transform(x_test)

	visualizer = Visualization_Manager()
	visualizer.save(train_results, y_train, file_name, dataset_name, "train")
	visualizer.save(test_results, y_test, file_name, dataset_name, "test")

	results = trustworthiness(x_test, test_results, n_neighbors=5)

	results_dir = Path("output") / file_name
	results_dir.mkdir(parents=True, exist_ok=True)
	results_file_path = results_dir / f"{dataset_name}.txt"

	if results_file_path.exists():
		results_file_path.unlink()

	with open(results_file_path, "w") as file:
		file.write(f"{dataset_name}\n")
		file.write(f"{technique_name}\n")
		file.write(f"{time_train}\n")
		file.write(f"{time_test}\n")
		file.write(f"{results}\n")

@pytest.mark.glass_identification
def test_glass_identification(max_muestras_train, max_muestras_test):
	tester = Model_Tester()
	dataset_name = "glass_identification"
	train_path = Path("datasets") / dataset_name / f"{dataset_name}_train.csv"
	test_path = Path("datasets") / dataset_name / f"{dataset_name}_test.csv"

	if not (train_path.exists() and test_path.exists()):
		downloader = Dataset_Downloader()
		train_path, test_path = downloader.download_glass_identification()

	x_train, y_train = tester.sample(train_path, max_muestras_train)
	x_test, y_test = tester.sample(test_path, max_muestras_test)

	scaler = MinMaxScaler()
	x_train = scaler.fit_transform(x_train)
	x_test = scaler.transform(x_test)
	data_dim = x_train.shape[1]

	detector = Mixed_Manifold_Detector(
		autoencoder=None,
		manifold_alg=LocallyLinearEmbedding(n_components=2),
		data_dimension=data_dim,
		only_manifold=True
	)

	tester.set_model(detector)

	train_results, time_train = tester.fit_transform(x_train)
	test_results, time_test = tester.transform(x_test)

	visualizer = Visualization_Manager()
	visualizer.save(train_results, y_train, file_name, dataset_name, "train")
	visualizer.save(test_results, y_test, file_name, dataset_name, "test")

	results = trustworthiness(x_test, test_results, n_neighbors=5)

	results_dir = Path("output") / file_name
	results_dir.mkdir(parents=True, exist_ok=True)
	results_file_path = results_dir / f"{dataset_name}.txt"

	if results_file_path.exists():
		results_file_path.unlink()

	with open(results_file_path, "w") as file:
		file.write(f"{dataset_name}\n")
		file.write(f"{technique_name}\n")
		file.write(f"{time_train}\n")
		file.write(f"{time_test}\n")
		file.write(f"{results}\n")
