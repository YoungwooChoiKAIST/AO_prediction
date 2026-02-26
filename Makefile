.PHONY: experiment ridge test

experiment:
	python scripts/run_experiment.py --dataset both --target_col "MISSE-2 erosion yield (cm^3/atom)"

ridge:
	PYTHONPATH=. python scripts/run_ridge.py

gb:
	PYTHONPATH=. python scripts/run_experiment.py --dataset x --model gb

test:
	PYTHONPATH=. python -m pytest -q
