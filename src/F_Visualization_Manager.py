import matplotlib.pyplot as plt
from pathlib import Path
from typing import Literal
import matplotlib
matplotlib.use('Agg')

class Visualization_Manager:
	def __init__(self, output_dir="output"):
		self.output_dir = Path(output_dir)
		self.output_dir.mkdir(parents=True, exist_ok=True)

	def _create_plot(self, embeddings, labels):
		fig = plt.figure(figsize=(10, 8))
		scatter = plt.scatter(
			embeddings[:, 0],
			embeddings[:, 1],
			c=labels,
			cmap="tab10",
			alpha=0.7,
			s=10,
			edgecolor="none",
		)
		legend = plt.legend(
			*scatter.legend_elements(num=None),
			loc="best",
			frameon=True,
			title="Clases"
		)
		plt.gca().add_artist(legend)
		plt.grid(True, linestyle="--", alpha=0.4)
		plt.tight_layout()
		return fig

	def show(self, embeddings, labels, **ignore):
		fig = self._create_plot(embeddings, labels)
		plt.show()
		plt.close(fig)

	def save(self, embeddings, labels, dir_name, dataset_name, dataset_type: Literal["train", "test"] = "train"):

		dir_name = "output" / Path(dir_name)

		dir_name.mkdir(parents=True, exist_ok=True)

		filename = f"{dataset_name}_{dataset_type}.png"
		save_path = dir_name / filename

		if save_path.exists():
			save_path.unlink()

		fig = self._create_plot(embeddings, labels)
		fig.savefig(save_path)

		plt.close(fig)

	def show_and_save(self, embeddings, labels, dir_name, dataset_name, dataset_type: Literal["train", "test"] = "train"):
		self.save(embeddings, labels, dir_name, dataset_name, dataset_type)
		self.show(embeddings, labels)
