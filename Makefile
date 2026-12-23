.PHONY: setup data train test lint api

setup:
	python -m pip install -e ".[dev]"

data:
	python scripts/download_data.py

train:
	python scripts/train.py --config configs/train.json

test:
	pytest -q

lint:
	ruff check src tests scripts

api:
	uvicorn bikedemand.api:app --reload
