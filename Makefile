PYTHON ?= .venv/bin/python

.PHONY: test scorecard train benchmark-stage2 towns-packaged stage3b

test:
	$(PYTHON) -m unittest discover -s tests -t .

scorecard:
	$(PYTHON) validation/scorecard.py

train:
	$(PYTHON) validation/train_abundance.py

benchmark-stage2:
	$(PYTHON) validation/stage2_spatial_cv_benchmark.py

towns-packaged:
	$(PYTHON) validation/town_networks_test.py --save-packaged

stage3b:
	$(PYTHON) validation/stage3b_terrain_and_jev_analysis.py
