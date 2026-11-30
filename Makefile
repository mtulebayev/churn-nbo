.PHONY: install pipeline eda test all

install:
	pip install -r requirements.txt

pipeline:
	python -m src.pipeline

eda:
	jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb

test:
	pytest -q

all: pipeline eda test
