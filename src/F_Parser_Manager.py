import sys
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from src.F_Dataset_Downloader import Dataset_Downloader

class Parser_Manager:
	def __call__(self, max_train: int | None = None, max_test: int | None = None):

		if len(sys.argv) == 1:
			path = Path("datasets/mnist")
			if not (path.exists() and path.is_dir() and len(list(path.glob("*.csv"))) == 2):
				downloader = Dataset_Downloader()
				downloader.download_mnist()
			sys.argv.append("datasets/mnist")

		if len(sys.argv) < 2 or len(sys.argv) > 3:
			raise ValueError("Llamada incorrecta.")

		if len(sys.argv) == 2:
			path = Path(sys.argv[1])
			if not path.exists():
				raise FileNotFoundError("La ruta no existe.")

			if path.is_dir():
				files = list(path.glob("*.csv"))
				train_files = [file for file in files if file.name.endswith("_train.csv")]
				test_files = [file for file in files if file.name.endswith("_test.csv")]

				if len(train_files) == 1 and len(test_files) == 1:
					df_train = pd.read_csv(train_files[0])
					if "label" not in df_train.columns:
						raise ValueError("El *_train.csv no tiene 'label', si es un problema no supervisado haz una columna 'label' con valores '-1'.")
					y_train = df_train.pop("label").to_numpy()
					x_train = df_train.to_numpy(dtype=float)

					df_test = pd.read_csv(test_files[0])
					if "label" not in df_test.columns:
						raise ValueError("El *_test.csv no tiene 'label', si es un problema no supervisado haz una columna 'label' con valores '-1'.")
					y_test = df_test.pop("label").to_numpy()
					x_test = df_test.to_numpy(dtype=float)

					dataset_path = train_files[0]

				elif len(files) == 1:
					df_all = pd.read_csv(files[0])
					if "label" not in df_all.columns:
						raise ValueError("El *.csv no tiene 'label', si es un problema no supervisado haz una columna 'label' con valores '-1'.")
					y_all = df_all.pop("label").to_numpy()
					x_all = df_all.to_numpy(dtype=float)

					x_train, x_test, y_train, y_test = train_test_split(
						x_all, y_all, test_size=0.2, stratify=y_all, random_state=42
					)
					dataset_path = files[0]
				else:
					raise ValueError(f"El directorio debe contener 1 solo *.csv, o un par *_train.csv y *_test.csv.")

			elif path.is_file():
				if path.suffix != ".csv":
					raise ValueError("El archivo proporcionado debe ser *.csv.")

				df_all = pd.read_csv(path)
				if "label" not in df_all.columns:
					raise ValueError("El *.csv no tiene 'label', si es un problema no supervisado haz una columna 'label' con valores '-1'.")
				y_all = df_all.pop("label").to_numpy()
				x_all = df_all.to_numpy(dtype=float)

				x_train, x_test, y_train, y_test = train_test_split(
					x_all, y_all, test_size=0.2, stratify=y_all, random_state=42
				)
				dataset_path = path
			else:
				raise ValueError(f"La ruta no es un archivo ni un directorio válido.")

		if len(sys.argv) == 3:
			train_path = Path(sys.argv[1])
			test_path = Path(sys.argv[2])

			if not (train_path.is_file() and test_path.is_file() and train_path.suffix == ".csv" and test_path.suffix == ".csv"):
				raise ValueError("Debe proporcionar dos *.csv válidos.")

			df_train = pd.read_csv(train_path)
			if "label" not in df_train.columns:
				raise ValueError("El *_train.csv no tiene 'label', si es un problema no supervisado haz una columna 'label' con valores '-1'.")
			y_train = df_train.pop("label").to_numpy()
			x_train = df_train.to_numpy(dtype=float)

			df_test = pd.read_csv(test_path)
			if "label" not in df_test.columns:
				raise ValueError("El *_test.csv no tiene 'label', si es un problema no supervisado haz una columna 'label' con valores '-1'.")
			y_test = df_test.pop("label").to_numpy()
			x_test = df_test.to_numpy(dtype=float)

			dataset_path = train_path

		dataset_name = dataset_path.stem
		if dataset_name.endswith("_train"):
			dataset_name = dataset_name[:-6]

		if max_train and max_train < x_train.shape[0]:
			x_train = x_train[:max_train]
			y_train = y_train[:max_train]

		if max_test and max_test < x_test.shape[0]:
			x_test = x_test[:max_test]
			y_test = y_test[:max_test]

		return x_train, y_train, x_test, y_test, dataset_name
