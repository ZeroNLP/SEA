import sys

from .config import load_yaml_config
from .training import run_train


def launch():
    config_path = sys.argv[1]
    config = load_yaml_config(config_path)
    run_train(config)


if __name__ == "__main__":
    launch()
