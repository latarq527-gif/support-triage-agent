.PHONY: install eval gate test lint fmt ask clean

install:
	pip install -r requirements-dev.txt

eval:
	python -m support_agent.cli eval --out reports/eval-scripted.json

gate:
	python -m support_agent.cli gate --report reports/eval-scripted.json

test:
	pytest -q

lint:
	ruff check support_agent tests

fmt:
	ruff format support_agent tests
	ruff check --fix support_agent tests

ask:
	python -m support_agent.cli ask --text "$(TEXT)"

clean:
	rm -rf .pytest_cache .ruff_cache **/__pycache__
