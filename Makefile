PY ?= python3
PROCS ?= 5
export OMP_NUM_THREADS = 1
export OPENBLAS_NUM_THREADS = 1
export MKL_NUM_THREADS = 1

.PHONY: build smoke reproduce paper-trials check-published test sanitize verify clean-smoke

build:
	$(PY) -m compileall -q coast scripts tests

# Fast end-to-end run of every interface on a reduced workload (about one minute).
smoke:
	$(PY) scripts/run_pipeline.py --config configs/smoke.json --processes 2

# Primary reproduction: five seeds x 22,328 requests per serving condition.
reproduce:
	$(PY) scripts/run_pipeline.py --config configs/default.json --processes $(PROCS)

# Same pipeline with the full 40-trial search for every learned router.
paper-trials:
	$(PY) scripts/run_pipeline.py --config configs/paper_trials.json --processes $(PROCS)

check-published:
	$(PY) scripts/check_published.py

test:
	$(PY) -m pytest -q tests

sanitize:
	$(PY) scripts/sanitize_artifact.py

verify: build test check-published smoke sanitize

clean-smoke:
	rm -rf results/smoke
