PYTHON      ?= python
DATA_DIR    ?= data
MODEL_DIR   ?= models
RESULTS_DIR ?= results
EPOCHS      ?= 5
BATCH_SIZE  ?= 128

COMMON_ARGS := --data-dir "$(DATA_DIR)" \
               --model-dir "$(MODEL_DIR)" \
               --results-dir "$(RESULTS_DIR)"

TRAIN_ARGS := $(COMMON_ARGS) \
              --epochs "$(EPOCHS)" \
              --batch-size "$(BATCH_SIZE)"

.PHONY: help download train train-english train-bulgarian evaluate run all

help:
	@echo "make download         Download both datasets"
	@echo "make train            Train both models"
	@echo "make train-english    Train English model"
	@echo "make train-bulgarian  Train Bulgarian model"
	@echo "make evaluate         Evaluate both models"
	@echo "make run              Launch GUI"
	@echo "make all              Download, train and evaluate"
	@echo ""
	@echo "EPOCHS=$(EPOCHS), BATCH_SIZE=$(BATCH_SIZE)"

download:
	PYTHON="$(PYTHON)" bash download_data.sh

train-english:
	$(PYTHON) src/train.py --language english $(TRAIN_ARGS)

train-bulgarian:
	$(PYTHON) src/train.py --language bulgarian $(TRAIN_ARGS)

train:
	$(PYTHON) src/train.py --language all $(TRAIN_ARGS)

evaluate:
	$(PYTHON) src/evaluate.py --language all $(COMMON_ARGS)

run:
	$(PYTHON) src/draw.py --model-dir "$(MODEL_DIR)"

all:
	$(MAKE) download
	$(MAKE) train
	$(MAKE) evaluate
