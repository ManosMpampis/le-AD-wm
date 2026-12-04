"""Check log isolation and file handling across experiment runs."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.utils import Logger


def messages(path):
    return [line.split("]: ", 1)[1] for line in path.read_text().splitlines()]


def main():
    with TemporaryDirectory() as temporary:
        directory = Path(temporary)
        training_path = directory / "log.txt"
        scoring_path = directory / "score.txt"
        training = Logger("original", verbose=2, file_path=directory, use_tensorboard=False)
        training.info("train started")
        assert messages(training_path) == ["train started"]
        scoring = Logger("original", verbose=2, file_path=directory, use_tensorboard=False, file_name="score")
        training.info("train continued")
        scoring.info("scored")
        scoring.finalize()
        training.info("train finished")
        training.finalize()
        training.finalize()
        training.error("after finalize")
        assert messages(training_path) == ["train started", "train continued", "train finished"]
        assert messages(scoring_path) == ["scored"]

        fresh = Logger("original", verbose=2, file_path=directory, use_tensorboard=False)
        fresh.info("new experiment")
        fresh.finalize()
        assert messages(training_path) == ["new experiment"]

        resumed = Logger("original", verbose=2, file_path=directory, use_tensorboard=False, append=True)
        resumed.info("resumed")
        resumed.finalize()
        assert messages(training_path) == ["new experiment", "resumed"]
    print("Logger isolation, immediate writes, fresh starts, and resume passed.")


if __name__ == "__main__":
    main()
