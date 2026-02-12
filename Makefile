.PHONY: experiment test

experiment:
	python scripts/run_experiment.py --dataset both --target_col "MISSE-2 erosion yield (cm^3/atom)"

test:
	python -m pytest -q
