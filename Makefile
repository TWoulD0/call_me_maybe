.PHONY: install run debug clean lint lint-strict

install:
	pip install flake8 mypy

run:
	python3 -m src

debug:
	python3 -m pdb -m src

clean:
	rm -rf __pycache__ */__pycache__ */*/__pycache__
	rm -rf .mypy_cache .pytest_cache
	rm -rf data/output

lint:
	python3 flake8 .
	python3 mypy . --warn-return-any --warn-unused-ignores \
		--ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

lint-strict:
	python3 flake8 .
	python3 mypy . --strict