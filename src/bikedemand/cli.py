import argparse
import json
import logging
from pathlib import Path

from bikedemand.training import train_model

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Train the hourly bike demand model")
    parser.add_argument("--config", default="configs/train.json")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    config = json.loads(Path(args.config).read_text())
    metrics = train_model(**config)
    logger.info("Test metrics: %s", metrics["test"])


if __name__ == "__main__":
    main()
