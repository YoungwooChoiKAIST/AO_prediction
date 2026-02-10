.PHONY: experiment test

experiment:
	python3 scripts/run_experiment.py --data_path properties_database_STAR_MISSE2_Filtered.csv --target_col "MISSE-2 erosion yield (cm^3/atom)"

test:
	python3 -m pytest -q
