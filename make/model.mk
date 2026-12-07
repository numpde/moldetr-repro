.PHONY: test/model
override export CANDIDATE_GPU := $(if $(filter command line,$(origin CANDIDATE_GPU)),$(value CANDIDATE_GPU))
test/model: ## Qualify published S10, InputReader and SDK batches; PROFILE=worker-cuda also requires CANDIDATE_GPU.
	@$(provider_inputs); profile=worker-cpu; suite=model; \
	if [[ " $$REPRO_EXPLICIT_INPUTS " == *' PROFILE '* ]]; then profile=$$(choose PROFILE 'worker-cpu worker-cuda'); fi; \
	if [[ $$profile == worker-cuda ]]; then \
	    [[ -n $$CANDIDATE_GPU ]] || { printf '%s\n' 'Supply CANDIDATE_GPU on the make command line for CUDA model qualification.' >&2; exit 2; }; \
	    suite=model-cuda; \
	fi; \
	exec bash "$(provider_tools)/test.sh" "$(REPOSITORY_ROOT)" "$$NMR_SELECTED_DOCKER_ENDPOINT" "$$profile" "$$suite" "$$REPRO_TEST_PATTERN" "$$REPRO_TEST_WORKERS"
