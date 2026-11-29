override export IMAGE_NAMESPACE := moldetr
override export UPSTREAM_PACKAGE := $(IMAGE_NAMESPACE)

include $(REPOSITORY_ROOT)/make/model.mk
