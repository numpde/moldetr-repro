"""Run the model operations through the SDK's native scientific host."""

from collections.abc import AsyncIterator
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass

from provider_core.batch_call import BatchCall, BatchPolicy
from provider_core.execution_setup import ExecutionSettings
from provider_core.process_call import ProcessCall

if __package__:
    from model.binding import Inference, construct, inference_method
else:
    from binding import Inference, construct, inference_method


@dataclass
class Provider:
    inference: ProcessCall
    offering: dict
    batches: BatchCall


def open_provider(deployment: dict, *, load_reporting=None) -> AbstractAsyncContextManager[Provider]:
    """Configure one shared scientific owner before starting its model.

    Each batch captures the loader's current execution settings when its native
    analysis opens. Participant Sessions retain their separate output policies;
    those policies neither split batches nor change this host's loader.
    """

    execution = ExecutionSettings(deployment["execution"])

    inference = execution.open_process_call(
        runner=deployment["runner"],
        contribution_type=Inference,
        constructor=construct,
        startup=deployment["model"],
        method=inference_method,
        load_reporting=load_reporting,
    )

    policy = BatchPolicy(**deployment["batch"])

    return _started_provider(inference, offering=deployment["offering"], policy=policy)


@asynccontextmanager
async def _started_provider(inference, *, offering, policy) -> AsyncIterator[Provider]:
    async with inference:
        batches = BatchCall.from_dataclass(call=inference, policy=policy)

        yield Provider(inference=inference, offering=offering, batches=batches)
