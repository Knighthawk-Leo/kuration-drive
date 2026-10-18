# Run these INSIDE a container:
#   laptop CLI:  docker compose run --rm dev make <target>
#   A6000 GPU:   docker compose -f docker-compose.gpu.yml run --rm dev make <target>
# The platform itself (api, agent, postgres, redis) is `docker compose up -d`, not make.
PY      ?= python src/main.py
RUN     ?= chunk1
ZIP     ?= data/Chunk_1.zip
JOBS    ?= $(shell nproc)
GPUS    ?= 4
PER_GPU ?= 2
STEPS   ?= 3000
CHUNK1_URL = https://huggingface.co/datasets/commaai/comma2k19/resolve/main/raw_data/Chunk_1.zip

.PHONY: help demo test web sample sample-data server-download server-prepare server-features server-train \
        server-evaluate server-all server-pack train-bundle smoke-train clean-run

help:
	@grep -E '^[a-z-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  %-17s %s\n",$$1,$$2}'

# ---------------------------------------------------------------- laptop (CPU)
demo: ## laptop: demo parquet (64 segments, logs only) -> IMU consistency, faults, arms
	$(PY) demo --run demo

test: ## unit + pipeline tests
	python -m pytest -q src/tests

web: ## Curation Explorer on :8000 (or: docker compose up web)
	uvicorn kdrive.webapp:app --host 0.0.0.0 --port 8000 --reload --reload-dir src

sample: ## laptop: 12 real video segments pulled from the remote zip (~450 MB), full video path
	$(PY) ingest --run sample --zip $(CHUNK1_URL) --video --routes 4 --per-route 3 --jobs 4
	$(PY) validate-flow --run sample
	$(PY) features --run sample --state video
	$(PY) tune --run sample --state video
	$(PY) detect --run sample --state video
	$(PY) arms --run sample --state video
	$(PY) evaluate --run sample --state video

sample-data: ## build samples/kuration-drive-sample.zip (15 real recordings, ~12 MB) to upload in the UI
	python src/scripts/make_sample.py

smoke-train: ## laptop: 40 CPU steps on the sample run, to check the training script end to end
	$(PY) train --run sample --state video --arm curated --seed 0 --steps 40 --batch 16 --loader-workers 2 \
	    --results artifacts/smoke-results

# ---------------------------------------------------------------- A6000 server
server-download: ## download Chunk_1.zip (8.7 GB) into data/
	@mkdir -p $(dir $(ZIP)) 2>/dev/null; test -w $(dir $(ZIP)) || { \
	  echo "ERROR: $(dir $(ZIP)) is not writable by uid $$(id -u) inside the container."; \
	  echo "On the HOST run:  export UID; export GID=\$$(id -g); sudo chown -R \$$(id -u):\$$(id -g) data"; \
	  echo "(Docker creates a missing bind-mount folder as root.)"; exit 1; }
	curl -L -C - --retry 5 -o $(ZIP) $(CHUNK1_URL)

server-prepare: ## decode all ~188 segments to the 160x120 frame cache + faults (CPU, JOBS parallel)
	$(PY) ingest --run $(RUN) --zip $(ZIP) --video --jobs $(JOBS)

server-features: ## flow validation, window scores, thresholds, fault table, 4 arms (CPU)
	$(PY) validate-flow --run $(RUN)
	$(PY) features --run $(RUN) --state video
	$(PY) tune --run $(RUN) --state video
	$(PY) detect --run $(RUN) --state video
	$(PY) arms --run $(RUN) --state video

server-train: ## 4 arms x 3 seeds on GPUS cards, PER_GPU runs per card (GPU)
	RUN=$(RUN) GPUS=$(GPUS) PER_GPU=$(PER_GPU) STEPS=$(STEPS) src/scripts/launch_training.sh

server-evaluate: ## CSVs, charts and summary for the web UI
	$(PY) evaluate --run $(RUN) --state video

server-all: server-prepare server-features server-train server-evaluate ## everything above, in order

BUNDLE ?= dataset1
SEED   ?= 0
BATCH  ?= 256
train-bundle: ## train on a platform training bundle untarred in bundles/ -> $(BUNDLE)-model.tgz (laptop demo: STEPS=150 BATCH=32)
	$(PY) train --artifacts bundles --run $(BUNDLE) --arm $(BUNDLE) --state video --seed $(SEED) \
	    --steps $(STEPS) --batch $(BATCH) --loader-workers 4 --results bundles/results
	tar czf $(BUNDLE)-model.tgz -C bundles/$(BUNDLE)/models $(BUNDLE)_video_s$(SEED)
	@echo "upload $(BUNDLE)-model.tgz on the platform's Models page"

server-pack: ## tarball of the run without the frame cache (~100 MB) to view in the laptop UI
	tar czf $(RUN)-light.tgz --exclude='artifacts/$(RUN)/frames' artifacts/$(RUN) results/$(RUN) src/configs/arms
	@echo "copy $(RUN)-light.tgz to the laptop repo root and: tar xzf $(RUN)-light.tgz"

clean-run: ## delete artifacts/$(RUN) (keeps results/)
	rm -rf artifacts/$(RUN)
