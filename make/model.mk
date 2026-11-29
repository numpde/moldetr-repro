.PHONY: test/model
test/model: ## Qualify the published checkpoint and SDK worker on CPU; requires DOCKER_CONTEXT.
	@$(operator_inputs); select_docker; \
	$(HOST_PYTHON) "$(REPOSITORY_ROOT)/make/runtime.py" test/model --host "$$docker_host"
