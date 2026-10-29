# micropilot_2d_annotation — SAM3.1 prompt masks -> YOLO boxes + masks.

CONDA_ENV ?= micropilot_2d_annotator
CONSTRAINTS ?= constraints.txt
SAM3_CKPT ?= checkpoints/sam3.1_multiplex.pt
# 0 refuses to download and requires the checkpoint already present (air-gapped / CI)
SAM3_ALLOW_DOWNLOAD ?= 1

# a session dir, a folder of sessions, or a folder of images; several separated by spaces
INPUTS    ?= ../micropilot_3d_annotation/data
OUT       ?= output
CONFIG    ?= config/default.yaml
PROMPTS   ?= config/prompts.yaml
LIMIT     ?= 0
# what `make synth` renders, e.g. SYNTH=config/synth_cones.yaml
SYNTH     ?= config/synth.yaml

# Never bare `python`: this machine exports ROS 2's python3.10 site-packages on PYTHONPATH.
# conda is resolved through scripts/find_conda.sh: make often sees no conda on PATH.
CONDA     = $(or $(addsuffix /bin/conda,$(shell ./scripts/find_conda.sh 2>/dev/null)),conda)
CONDA_RUN = env -u PYTHONPATH PIP_CONSTRAINT=$(CONSTRAINTS) $(CONDA) run -n $(CONDA_ENV) --no-capture-output

.PHONY: help setup env env-recreate vendor verify-env shell ckpt annotate debug annotator-gui kill-gui synth test

help: ## Show this help
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-13s %s\n", $$1, $$2}'

setup: env ckpt ## env + SAM3 checkpoint

env: ## conda env -> SAM3 submodule -> editable installs -> verify
	ENV_NAME=$(CONDA_ENV) ./scripts/setup_env.sh

env-recreate: ## Delete and rebuild the conda env
	ENV_NAME=$(CONDA_ENV) ./scripts/setup_env.sh --force-recreate

vendor: ## Check out thirdparty_lib/sam3 at its pinned commit
	git submodule update --init thirdparty_lib/sam3

verify-env: ## Functional env check, including one SAM3 inference if the checkpoint exists
	$(CONDA_RUN) python scripts/verify_env.py $(if $(wildcard $(SAM3_CKPT)),--ckpt $(SAM3_CKPT),)

shell: ## Shell inside the conda env with PYTHONPATH cleared
	env -u PYTHONPATH $(CONDA) run -n $(CONDA_ENV) --no-capture-output bash

ckpt: ## Resolve $(SAM3_CKPT): use it if present, else download from the gated HF repo
	@$(CONDA_RUN) python scripts/fetch_sam3.py --ckpt $(SAM3_CKPT) \
	  $(if $(filter 0,$(SAM3_ALLOW_DOWNLOAD)),--no-download,)

annotate: ## make annotate [INPUTS="dir ..."] [OUT=output] [LIMIT=n] [OVERWRITE=1]
	$(CONDA_RUN) python -m micropilot_2d_annotator.cli $(INPUTS) --out $(OUT) \
	  --config $(CONFIG) --prompts $(PROMPTS) --limit $(LIMIT) $(if $(OVERWRITE),--overwrite,)

debug: ## Render labels onto images -> $(OUT)/_debug/<scene>/ + counts [SCENE=name] [N=12 per camera, 0=all]
	$(CONDA_RUN) python -m micropilot_2d_annotator.debug --out $(OUT) --config $(CONFIG) \
	  $(addprefix --scene ,$(SCENE)) --per-group $(or $(N),12)

annotator-gui: ## Web editor for $(OUT)/<version>: fix labels, saved to <version>-reviewed [GUI_VERSION=v1.0-yolo]
	@cd tools/2d_annotator_web && DATAROOT=$(abspath $(OUT)) VERSION=$(or $(GUI_VERSION),v1.0-yolo) ./start.sh

kill-gui: ## Free the 2D annotator ports (8010, 5183) if a crashed run left them held
	@fuser -k 8010/tcp 5183/tcp 2>/dev/null || true
	@echo "2D annotator ports freed."

synth: ## Render SYNTH config, default config/synth.yaml (prompt x weather/time/... variations) -> data/synthetic/<name>/ [SYNTH=config/synth_cones.yaml] [SAMPLE="img ..."] [N=n]
	$(CONDA_RUN) python -m micropilot_2d_annotator.synth --config $(SYNTH) \
	  $(if $(SAMPLE),--sample $(SAMPLE),) $(if $(N),--n $(N),)

test: ## Unit tests (no GPU needed)
	$(CONDA_RUN) python -m pytest -q tests
