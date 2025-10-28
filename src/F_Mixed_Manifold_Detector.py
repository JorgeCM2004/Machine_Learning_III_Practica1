import sklearn
import numpy as np
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors

from src.F_Autoencoder import Autoencoder
from src.F_Autoencoder_Models import LinearAutoencoder

class Mixed_Manifold_Detector:
	def __init__(
		self,
		autoencoder: Autoencoder = None,
		manifold_alg: sklearn.base.TransformerMixin = None,
		data_dimension: int = 784,
		only_autoencoder: bool = False,
		only_manifold: bool = False
	) -> None:
		if only_autoencoder and only_manifold:
			raise ValueError("only_autoencoder y only_manifold no pueden ser ambos True.")

		if autoencoder is not None and not only_manifold:
			if not isinstance(autoencoder, Autoencoder):
				raise ValueError("autoencoder debe ser una instancia de la clase Autoencoder.")
		if manifold_alg is not None and not only_autoencoder:
			if not isinstance(manifold_alg, sklearn.base.TransformerMixin):
				raise ValueError("manifold_alg debe ser una instancia de TransformerMixin de sklearn.")

		self.only_autoencoder = only_autoencoder
		self.only_manifold = only_manifold

		if not only_manifold:
			self.autoencoder = autoencoder or LinearAutoencoder(data_dimension=data_dimension)
		else:
			self.autoencoder = None

		if not only_autoencoder:
			self.manifold_alg = manifold_alg or TSNE(n_components=2)
		else:
			self.manifold_alg = None

		self.train_data = None
		self.train_latent = None
		self.train_embeddings = None

	def fit(self, x: np.ndarray) -> None:
		self.fit_transform(x)

	def fit_transform(self, data: np.ndarray) -> np.ndarray:

		self.train_data = np.array(data)
		intermediate_data = data

		if self.only_autoencoder:
			embeddings = self.autoencoder.fit_transform(data)
			self.train_latent = embeddings
			self.train_embeddings = embeddings
			return embeddings

		elif self.only_manifold:
			embeddings = self.manifold_alg.fit_transform(data)
			self.train_embeddings = embeddings
			return embeddings

		else:
			intermediate_data = self.autoencoder.fit_transform(data)
			self.train_latent = np.array(intermediate_data)
			embeddings = self.manifold_alg.fit_transform(intermediate_data)
			self.train_embeddings = np.array(embeddings)
			return embeddings

	def transform(self, data: np.ndarray, k: int = 5) -> np.ndarray:

		if self.only_autoencoder:
			return self.autoencoder.transform(data)

		elif self.only_manifold:
			return self.manifold_alg.fit_transform(data)

		else:
			new_latent = self.autoencoder.transform(data)

			out_embeddings = np.zeros((len(data), 2))
			new_sample_mask = np.ones(len(data), dtype=bool)

			for i, sample in enumerate(data):
				is_training_sample = np.where((self.train_data == sample).all(axis=1))[0]

				if len(is_training_sample) > 0:
					out_embeddings[i] = self.train_embeddings[is_training_sample[0]]
					new_sample_mask[i] = False

			new_indices = np.where(new_sample_mask)[0]

			if len(new_indices) > 0:
				samples_to_interpolate = new_latent[new_sample_mask]

				nbrs = NearestNeighbors(n_neighbors=k, metric="euclidean")
				nbrs.fit(self.train_latent)

				distances, indices = nbrs.kneighbors(samples_to_interpolate)

				for j, (dist_row, idx_row) in enumerate(zip(distances, indices)):
					neighbor_embeds = self.train_embeddings[idx_row]

					weights = 1.0 / (dist_row + 1e-8)
					weights /= weights.sum()

					interpolated = np.average(neighbor_embeds, axis=0, weights=weights)

					original_index = new_indices[j]
					out_embeddings[original_index] = interpolated

			return out_embeddings
