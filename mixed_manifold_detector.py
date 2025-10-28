from sklearn.preprocessing import MinMaxScaler
from src.F_Autoencoder_Models import LinearAutoencoder, DenoisingSparseAutoencoder, DenoisingSparseAutoencoder
from sklearn.manifold import TSNE, LocallyLinearEmbedding
from src.F_Mixed_Manifold_Detector import Mixed_Manifold_Detector
from src.F_Parser_Manager import Parser_Manager
from src.F_Visualization_Manager import Visualization_Manager

def main():
	parser = Parser_Manager()
	x_train, y_train, x_test, y_test, dataset_name = parser(max_train=1000, max_test=500)

	scaler = MinMaxScaler()
	x_train = scaler.fit_transform(x_train)
	x_test = scaler.transform(x_test)

	# autoencoder = LinearAutoencoder(
	# 	data_dimension=x_train.shape[1]
	# )

	# manifold = TSNE(
	# 	n_components=2
	# )

	detector = Mixed_Manifold_Detector(
		# autoencoder=autoencoder,
		# manifold_alg=manifold,
		data_dimension=x_train.shape[1]
	)

	train_results = detector.fit_transform(x_train)
	test_results = detector.transform(x_test)

	visualizer = Visualization_Manager()
	visualizer.show_and_save(train_results, y_train, "mixed_manifold_detector", dataset_name, "train")
	visualizer.show_and_save(test_results, y_test, "mixed_manifold_detector", dataset_name, "test")

if __name__ == "__main__":
	main()
