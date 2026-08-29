.PHONY: install install-dev run run-local run-cloud test lint

install:
	pip install -r requirements.txt

install-dev:
	pip install -e ".[dev]"

run-local:
	streamlit run apps/app_r1_local.py

run-cloud:
	streamlit run apps/app_v4_cloud.py

test:
	pytest

lint:
	ruff check src apps tests
