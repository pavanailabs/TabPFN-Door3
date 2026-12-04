PY ?= .venv/bin/python
AF ?= $(HOME)/.autofit/bin/autofit-python

.PHONY: all setup data estimate context submission collect report

all: data report

setup:
	uv venv -p 3.12 .venv
	uv pip install -p .venv -r requirements.txt

data:
	"$(PY)" src/data.py
	"$(PY)" src/splits.py

estimate:
	"$(PY)" src/quote.py

# Needs the Autofit sessions in ~/.autofit/sessions (see README). Runs already
# in results/runs.csv are skipped.
context:
	"$(AF)" src/context.py --session 8cde6d --experiment baseline --contexts 100000 599689
	"$(AF)" src/context.py --session 8cde6d --single --contexts 100000 300000 599689
	"$(AF)" src/context.py --session 8cde6d --contexts 100000
	"$(AF)" src/context.py --session 2c123d --single --contexts 100000 599689
	"$(AF)" src/context.py --session 6c6ccd --single --contexts 100000
	"$(AF)" src/context.py --session 2c123d --single --contexts 699689 --kaggle

# Rebuild the submitted model from its committed train.py and predict the
# Kaggle test set (~2M TabPFN tokens).
submission:
	"$(AF)" src/context.py --session 2c123d --contexts 699689 --kaggle \
		--script results/autofit/2c123d_B_steered/scripts/015_career_start_age/train.py

collect:
	"$(PY)" src/collect.py

report:
	"$(PY)" src/report.py
