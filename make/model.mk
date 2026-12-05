.PHONY: test/model
test/model: ## Qualify published S10 predictions, InputReader and the CPU SDK worker under the shared test owner.
	@$(provider_inputs); exec bash "$(provider_tools)/test.sh" "$(REPOSITORY_ROOT)" "$$NMR_SELECTED_DOCKER_ENDPOINT" worker-cpu model "$$REPRO_TEST_PATTERN" "$$REPRO_TEST_WORKERS"
