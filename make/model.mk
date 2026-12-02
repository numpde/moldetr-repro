.PHONY: test/model
test/model: ## Qualify the published checkpoint and SDK worker on CPU; requires DOCKER_CONTEXT.
	@$(operator_inputs); select_docker; \
	PYTHONPATH="$(REPOSITORY_ROOT)" $(HOST_PYTHON) -m make.runtime test/model --host "$$docker_host"
