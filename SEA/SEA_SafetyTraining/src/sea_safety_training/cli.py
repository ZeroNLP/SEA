import os
import random
import subprocess
import sys
from enum import Enum, unique

from . import __version__
from .utils import get_device_count, get_logger, print_env


USAGE = (
    "-" * 68
    + "\n"
    + "| Usage:                                                               |\n"
    + "|   sea-safety-train train <config.yaml>: train models            |\n"
    + "|   sea-safety-train env: show environment info                   |\n"
    + "|   sea-safety-train version: show version info                   |\n"
    + "-" * 68
)

logger = get_logger(__name__)


@unique
class Command(str, Enum):
    ENV = "env"
    TRAIN = "train"
    VER = "version"
    HELP = "help"


def main():
    command = sys.argv.pop(1) if len(sys.argv) != 1 else Command.HELP
    if command == Command.ENV:
        print_env()
    elif command == Command.TRAIN:
        from . import launcher

        if len(sys.argv) != 2:
            raise SystemExit("Usage: sea-safety-train train <config.yaml>")
        force_torchrun = os.getenv("FORCE_TORCHRUN", "0").lower() in ["true", "1"]
        if force_torchrun or get_device_count() > 1:
            master_addr = os.getenv("MASTER_ADDR", "127.0.0.1")
            master_port = os.getenv("MASTER_PORT", str(random.randint(20001, 29999)))
            process = subprocess.run([
                "torchrun", "--nnodes", os.getenv("NNODES", "1"),
                "--node_rank", os.getenv("NODE_RANK", "0"),
                "--nproc_per_node", os.getenv("NPROC_PER_NODE", str(get_device_count())),
                "--master_addr", master_addr, "--master_port", master_port,
                "-m", launcher.__name__, *sys.argv[1:],
            ])
            sys.exit(process.returncode)
        launcher.launch()
    elif command == Command.VER:
        print(__version__)
    else:
        print(USAGE)


if __name__ == "__main__":
    main()
