from typing import Literal
from torch import nn
import torch
from abc import ABC, abstractmethod

class Autoencoder(ABC, nn.Module):
	def __init__(self,
				data_dimension: int,
				epochs=100,
				error_threshold=0,
				batch_size=32,
				learning_rate = 1e-3,
				loss_fn: nn.Module | None = None,
				device: Literal["cpu", "cuda"] = "cuda" if torch.cuda.is_available() else "cpu"
				) -> None:

		super().__init__()

		self.data_dimension = data_dimension
		self.epochs = epochs
		self.error_threshold = error_threshold
		self.batch_size = batch_size
		self.loss_fn = loss_fn or nn.MSELoss()
		self.learning_rate = learning_rate
		self.device = device

		self.encoder: nn.Module | None = None
		self.decoder: nn.Module | None = None
		self.optimizer: torch.optim.Optimizer | None = None

	@abstractmethod
	def fit(self, x: torch.Tensor) -> None:
		pass

	@abstractmethod
	def transform(self, x: torch.Tensor) -> torch.Tensor:
		pass

	@abstractmethod
	def forward(self, x: torch.Tensor) -> torch.Tensor:
		pass

	def fit_transform(self, x):
		self.fit(x)
		return self.transform(x)
