.PHONY: install run debug clean lint lint-strict test

install:
	uv sync

run:
	uv run python -m src

debug:
	uv run python -m pdb -m src

clean:
	rm -rf __pycache__ src/__pycache__ tests/__pycache__
	rm -rf .mypy_cache .pytest_cache
	rm -rf data/output

lint:
	uv run flake8 .
	uv run mypy . --warn-return-any --warn-unused-ignores \
		--ignore-missing-imports --disallow-untyped-defs --check-untyped-defs \
		--exclude '(llm_sdk|moulinette|build|data|\.venv)'
lint-strict:
	uv run flake8 .
	uv run mypy . --strict
