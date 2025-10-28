from torch import nn
import torch
from tqdm import tqdm
from typing import Literal
from src.F_Autoencoder import Autoencoder

class LinearAutoencoder(Autoencoder):
	def __init__(self,
				 data_dimension: int,
				 dim_encoder=32,
				 optimizer: type[torch.optim.Optimizer] | None = None,
				 epochs=100,
				 error_threshold=0,
				 batch_size=32,
				 learning_rate=1e-3,
				 loss_fn: nn.Module | None = None,
				 device: Literal["cpu", "cuda"] = "cuda" if torch.cuda.is_available() else "cpu"
				 ):
		super().__init__(
			data_dimension=data_dimension,
			epochs=epochs,
			error_threshold=error_threshold,
			batch_size=batch_size,
			learning_rate=learning_rate,
			loss_fn=loss_fn,
			device=device
		)

		self.encoder = nn.Sequential(
			nn.Linear(self.data_dimension, 128),
			nn.ReLU(),
			nn.Linear(128, 64),
			nn.ReLU(),
			nn.Linear(64, dim_encoder),
		)

		self.decoder = nn.Sequential(
			nn.Linear(dim_encoder, 64),
			nn.ReLU(),
			nn.Linear(64, 128),
			nn.ReLU(),
			nn.Linear(128, self.data_dimension),
			nn.Sigmoid(),
		)

		self.optimizer = (optimizer or torch.optim.Adam)(self.parameters(), lr=self.learning_rate)
		self.to(self.device)

	def forward(self, x):
		x = self.encoder(x)
		return self.decoder(x)

	def fit(self, x) -> None:
		x = torch.tensor(x, dtype=torch.float32).to(self.device)
		dataset = torch.utils.data.DataLoader(x, batch_size=self.batch_size, shuffle=True)
		self.train()

		for epoch in range(self.epochs):
			epoch_loss = 0.0
			with tqdm(dataset, desc=f"Training autoencoder: Epoch: {epoch+1}/{self.epochs}", unit="batch", leave=False) as pbar:
				for batch in pbar:
					self.optimizer.zero_grad()
					reconstruction = self.forward(batch)
					loss = self.loss_fn(reconstruction, batch)
					loss.backward()
					self.optimizer.step()
					epoch_loss += loss.item()

				epoch_avg_loss = epoch_loss / len(dataset)
				pbar.set_postfix(loss=f"{epoch_avg_loss:.4f}")

			if self.error_threshold > 0 and epoch_avg_loss < self.error_threshold:
				break

	def transform(self, x):
		self.eval()
		with torch.no_grad():
			x = torch.tensor(x, dtype=torch.float32).to(self.device)
			x = self.encoder(x)
		if x.is_cuda:
			return x.cpu().numpy()
		return x.numpy()


class DenoisingSparseAutoencoder(Autoencoder):
	def __init__(self,
				 data_dimension: int,
				 dim_encoder=32,
				 sparsity_weight=1e-5,
				 optimizer: type[torch.optim.Optimizer] | None = None,
				 epochs=100,
				 error_threshold=0,
				 batch_size=32,
				 learning_rate=1e-3,
				 loss_fn: nn.Module | None = None,
				 device: Literal["cpu", "cuda"] = "cuda" if torch.cuda.is_available() else "cpu"
				 ):

		super().__init__(
			data_dimension=data_dimension,
			epochs=epochs,
			error_threshold=error_threshold,
			batch_size=batch_size,
			learning_rate=learning_rate,
			loss_fn=loss_fn,
			device=device
		)

		self.encoder = nn.Sequential(
			nn.Linear(self.data_dimension, 128),
			nn.ReLU(),
			nn.Linear(128, 64),
			nn.ReLU(),
			nn.Linear(64, dim_encoder),
		)

		self.decoder = nn.Sequential(
			nn.Linear(dim_encoder, 64),
			nn.ReLU(),
			nn.Linear(64, 128),
			nn.ReLU(),
			nn.Linear(128, self.data_dimension),
			nn.Sigmoid(),
		)

		self.sparsity_weight = sparsity_weight
		self.optimizer = (optimizer or torch.optim.Adam)(self.parameters(), lr=self.learning_rate)
		self.to(self.device)


	def forward(self, x):
		latent_representation = self.encoder(x)
		reconstruction = self.decoder(latent_representation)
		return reconstruction, latent_representation

	def fit(self, x) -> None:
		x = torch.tensor(x, dtype=torch.float32).to(self.device)
		dataset = torch.utils.data.DataLoader(x, batch_size=self.batch_size, shuffle=True)
		self.train()

		for epoch in range(self.epochs):
			epoch_loss = 0.0
			with tqdm(dataset, desc=f"[SparseAE] Época {epoch+1}/{self.epochs}", unit="batch", leave=False) as pbar:
				for batch in pbar:
					self.optimizer.zero_grad()
					reconstruction, latent = self.forward(batch)
					reconstruction_loss = self.loss_fn(reconstruction, batch)
					sparsity_loss = self.sparsity_weight * torch.abs(latent).mean()
					loss = reconstruction_loss + sparsity_loss
					loss.backward()
					self.optimizer.step()
					epoch_loss += loss.item()
				epoch_avg_loss = epoch_loss / len(dataset)
				pbar.set_postfix(loss=f"{epoch_avg_loss:.4f}")

			if self.error_threshold > 0 and epoch_avg_loss < self.error_threshold:
				break

	def transform(self, x):
		self.eval()
		with torch.no_grad():
			x = torch.tensor(x, dtype=torch.float32).to(self.device)
			x = self.encoder(x)
		if x.is_cuda:
			return x.cpu().numpy()
		return x.numpy()


class DenoisingSparseAutoencoder(Autoencoder):
	def __init__(self,
				 data_dimension: int,
				 dim_encoder=32,
				 noise_factor=0.1,
				 sparsity_weight=1e-5,
				 optimizer: type[torch.optim.Optimizer] | None = None,
				 epochs=100,
				 error_threshold=0,
				 batch_size=32,
				 learning_rate=1e-3,
				 loss_fn: nn.Module | None = None,
				 device: Literal["cpu", "cuda"] = "cuda" if torch.cuda.is_available() else "cpu"
				 ):

		super().__init__(
			data_dimension=data_dimension,
			epochs=epochs,
			error_threshold=error_threshold,
			batch_size=batch_size,
			learning_rate=learning_rate,
			loss_fn=loss_fn,
			device=device
		)

		self.encoder = nn.Sequential(
			nn.Linear(self.data_dimension, 128),
			nn.ReLU(),
			nn.Linear(128, 64),
			nn.ReLU(),
			nn.Linear(64, dim_encoder),
		)

		self.decoder = nn.Sequential(
			nn.Linear(dim_encoder, 64),
			nn.ReLU(),
			nn.Linear(64, 128),
			nn.ReLU(),
			nn.Linear(128, self.data_dimension),
			nn.Sigmoid(),
		)

		self.noise_factor = noise_factor
		self.sparsity_weight = sparsity_weight
		self.optimizer = (optimizer or torch.optim.Adam)(self.parameters(), lr=self.learning_rate)
		self.to(self.device)

	def forward(self, x):
		latent_representation = self.encoder(x)
		reconstruction = self.decoder(latent_representation)
		return reconstruction, latent_representation

	def fit(self, x) -> None:
		x = torch.tensor(x, dtype=torch.float32).to(self.device)
		dataset = torch.utils.data.DataLoader(x, batch_size=self.batch_size, shuffle=True)
		self.train()

		for epoch in range(self.epochs):
			epoch_loss = 0.0
			with tqdm(dataset, desc=f"[DenoisingAE] Época {epoch+1}/{self.epochs}", unit="batch", leave=False) as pbar:
				for batch in pbar:
					self.optimizer.zero_grad()
					noise = self.noise_factor * torch.randn_like(batch)
					input_batch = torch.clamp(batch + noise, 0., 1.)
					reconstruction, latent = self.forward(input_batch)
					reconstruction_loss = self.loss_fn(reconstruction, batch)
					sparsity_loss = self.sparsity_weight * torch.abs(latent).mean()
					loss = reconstruction_loss + sparsity_loss
					loss.backward()
					self.optimizer.step()
					epoch_loss += loss.item()
				epoch_avg_loss = epoch_loss / len(dataset)
				pbar.set_postfix(loss=f"{epoch_avg_loss:.4f}")

			if self.error_threshold > 0 and epoch_avg_loss < self.error_threshold:
				break

	def transform(self, x):
		self.eval()
		with torch.no_grad():
			x = torch.tensor(x, dtype=torch.float32).to(self.device)
			x = self.encoder(x)
		if x.is_cuda:
			return x.cpu().numpy()
		return x.numpy()
