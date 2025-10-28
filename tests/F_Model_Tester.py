import pandas as pd
from time import time
from src.F_Mixed_Manifold_Detector import Mixed_Manifold_Detector

class Model_Tester:
	def fit_transform(self, x):
		time0 = time()
		results = self.model.fit_transform(x)
		time_out = time() - time0
		return results, time_out

	def transform(self, x):
		time0 = time()
		results = self.model.transform(x)
		time_out = time() - time0
		return results, time_out

	def set_model(self, model):
		self.model: Mixed_Manifold_Detector = model

	def sample(self, route, n_samples):
		df = pd.read_csv(route)
		if n_samples and n_samples < len(df):
			df = df.sample(n=n_samples)
		x_train, y_train = df.drop(columns=["label"]).values, df["label"].values
		return x_train, y_train
