.PHONY: install data train eval predict api app test clean all

PYTHON := python3
PYTHONPATH := src

install:
	$(PYTHON) -m pip install -e .

data:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) scripts/generate_sample_data.py --output-dir data/mvtec_ad

train:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) scripts/train.py --config configs/default.yaml

eval:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) scripts/evaluate.py --config configs/default.yaml

predict:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) scripts/predict.py --category cable --model hybrid

api:
	PYTHONPATH=$(PYTHONPATH) uvicorn app.api:app --host 0.0.0.0 --port 8000 --reload

app:
	PYTHONPATH=$(PYTHONPATH) streamlit run app/streamlit_app.py

test:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m unittest discover -s tests -v

all: data train eval test

clean:
	rm -rf artifacts/checkpoints/* artifacts/reports/* artifacts/figures/*
