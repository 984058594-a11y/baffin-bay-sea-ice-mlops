.PHONY: test validate train train-rehearsal serve monitor
PYTHON ?= python
export PYTHONPATH = src

test:
	$(PYTHON) -m pytest -q
validate:
	$(PYTHON) -c "from baffin.pipeline_v4 import validate_data; print('validated rows:',len(validate_data('data/processed/raw_paired_dataset.csv')))"
train:
	$(PYTHON) -m baffin.pipeline_v4 --backend tensorflow --epochs 60
train-rehearsal:
	$(PYTHON) -m baffin.pipeline_v4 --backend torch --epochs 60
serve:
	$(PYTHON) -m uvicorn baffin.selected_api:app --host 127.0.0.1 --port 8000
monitor:
	$(PYTHON) -m baffin.monitor --csv data/processed/daily_coverage.csv --out reports/v4/monitoring_report.json

.PHONY: demo-check
demo-check:
	KERAS_BACKEND=torch $(PYTHON) verify_demo.py
