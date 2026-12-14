.PHONY: install test lint results charts

install:
	pip install -e ".[dev]"

test:
	pytest -q

lint:
	ruff check .
	ruff format --check .

results:
	python -m deliveryexp.run all

charts:
	python -m deliveryexp.run charts
