all: data supervised optimization test report
data:
	python data/download.py
supervised:
	cd src/supervised && python eda.py && python train_models.py
optimization:
	python src/optimization/experiment.py
test:
	pytest -q tests
report:
	python reports/build_report.py
