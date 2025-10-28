import pytest

# Hecho por Gemini

def pytest_addoption(parser):
    parser.addoption(
        "--max-muestras-train",
        action="store",
        default=None,
        type=int,
        help="Máximo número de muestras de entrenamiento a usar."
    )
    parser.addoption(
        "--max-muestras-test",
        action="store",
        default=None,
        type=int,
        help="Máximo número de muestras de test a usar."
    )

def pytest_configure(config):
    max_train_opt = config.getoption("--max-muestras-train")
    max_test_opt = config.getoption("--max-muestras-test")

    positional_args = config.args

    final_max_train = max_train_opt
    final_max_test = max_test_opt

    if len(positional_args) == 2 and positional_args[0].isdigit() and positional_args[1].isdigit():
        pos_max_train = int(positional_args[0])
        pos_max_test = int(positional_args[1])

        if max_train_opt is not None or max_test_opt is not None:
             pass # Silently prioritize positional args

        final_max_train = pos_max_train
        final_max_test = pos_max_test

        config.args = []

    config._custom_max_train = final_max_train
    config._custom_max_test = final_max_test

@pytest.fixture
def max_muestras_train(request):
    return request.config._custom_max_train

@pytest.fixture
def max_muestras_test(request):
    return request.config._custom_max_test
