"""Exercise the real SDK batch adapter with controlled process startup and replies."""

import unittest
from unittest.mock import AsyncMock, Mock, PropertyMock, patch

from provider_core.process_call import ProcessCall
from provider_core.scientific import HostedContribution
from provider_core.scientific_call import ErrorPolicy

from binding import Inference


class ProviderCase(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.started = False
        self.binding = HostedContribution(
            contribution=None,
            contribution_type=Inference,
            host="fixture",
            allocation_name="fixture",
            requirements=frozenset(),
        ).call(method=Inference.predict_batch)

        self.inference = AsyncMock(spec=ProcessCall)
        self.inference.error_policy = ErrorPolicy(max_attempts=1)
        self.inference._claim_batch = Mock()
        self.inference._release_batch = Mock()
        type(self.inference).binding = PropertyMock(side_effect=self.started_binding)
        self.inference.__aenter__.side_effect = self.start
        self.inference.__aexit__.side_effect = self.stop

        self.settings = patch("provider.ExecutionSettings")
        self.execution = self.settings.start().return_value
        self.addCleanup(self.settings.stop)
        self.execution.open_process_call.return_value = self.inference
        self.deployment = {
            "execution": {},
            "runner": {},
            "model": {"checkpoint_path": "/unused/checkpoint", "device": "cpu"},
            "offering": {},
            "batch": {
                "maximum_entries": 2,
                "collection_seconds": 0.01,
                "maximum_queued_input_bytes": 131072,
                "maximum_entry_input_bytes": 65536,
            },
        }

    def started_binding(self):
        if not self.started:
            raise RuntimeError("The operation binding is unavailable before process startup")
        return self.binding

    async def start(self):
        self.started = True
        return self.inference

    async def stop(self, *exception):
        self.started = False
        return False
