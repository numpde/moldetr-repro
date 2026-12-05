override .DEFAULT_GOAL := help
override REPOSITORY_ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
override export IMAGE_NAMESPACE := moldetr
override export UPSTREAM_PACKAGE := $(IMAGE_NAMESPACE)
include $(REPOSITORY_ROOT)/make/bootstrap/acquisition/tools/provider.mk
include $(REPOSITORY_ROOT)/make/model.mk

.PHONY: help upstream/init
help: ## List shared workflows and domain recipes; all selections are literal command-line inputs.
	@awk -F ':.*## ' '/^[a-z][a-z0-9_./-]*:.*## / { printf "  make %-28s %s\n", $$1, $$2 }' $(foreach path,$(MAKEFILE_LIST),"$(path)")

upstream/init: ## Initialize the declared scientific submodule.
	git -C "$(REPOSITORY_ROOT)" submodule sync -- model/upstream
	git -C "$(REPOSITORY_ROOT)" submodule update --init --checkout --depth 1 -- model/upstream

.PHONY: test/provider test/provider/normative test/provider/adversarial test/unit test/unit/normative test/unit/adversarial test/operator test/operator/normative test/operator/adversarial
# Each category is a declared test service. The shared owner captures source,
# selects the exact built image, executes the suite and retains its evidence.
test/provider: test/provider/normative test/provider/adversarial
test/unit: test/unit/normative test/unit/adversarial
test/provider/normative test/provider/adversarial:
	@$(provider_inputs); exec bash "$(provider_tools)/test.sh" "$(REPOSITORY_ROOT)" "$$NMR_SELECTED_DOCKER_ENDPOINT" provider provider-$(@F) "$$REPRO_TEST_PATTERN" "$$REPRO_TEST_WORKERS"
test/unit/normative test/unit/adversarial:
	@$(provider_inputs); exec bash "$(provider_tools)/test.sh" "$(REPOSITORY_ROOT)" "$$NMR_SELECTED_DOCKER_ENDPOINT" worker-cpu unit-$(@F) "$$REPRO_TEST_PATTERN" "$$REPRO_TEST_WORKERS"
test/operator: test/operator/normative test/operator/adversarial
test/operator/normative test/operator/adversarial:
	@exec bash "$(provider_tools)/test.sh" --host "$(REPOSITORY_ROOT)" "tests/operator/$(@F)" "$$REPRO_TEST_PATTERN" "$$REPRO_TEST_WORKERS"

.PHONY: weights/download weights/verify weights/sanitize weights/watch
weights/download: ## Acquire and verify declared checkpoints through NETWORK_INTERFACE.
	@$(provider_inputs); route=$$(choose_network_interface "$$NETWORK_INTERFACE_INPUT" "$$NETWORK_INTERFACE_INPUT_ORIGIN"); exec bash "$(provider_tools)/weights.sh" --operation "$(REPOSITORY_ROOT)" "$$NMR_SELECTED_DOCKER_ENDPOINT" download "$$route"
weights/verify: ## Verify retained checkpoint bytes offline.
weights/sanitize: ## Convert declared checkpoints without changing model meaning.
weights/verify weights/sanitize:
	@$(provider_inputs); exec bash "$(provider_tools)/weights.sh" --operation "$(REPOSITORY_ROOT)" "$$NMR_SELECTED_DOCKER_ENDPOINT" '$(@F)'
weights/watch: ## Watch checkpoint file sizes continuously; Ctrl+C retires the shared observer.
	@$(provider_inputs); exec bash "$(provider_tools)/weights.sh" --operation "$(REPOSITORY_ROOT)" "$$NMR_SELECTED_DOCKER_ENDPOINT" watch
