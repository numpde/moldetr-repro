"""Provider construction cannot expose an unstarted or incompatible operation."""

from provider import open_provider
from provider_fixtures import ProviderCase
from provider_core.scientific_call import ErrorPolicy


class ProviderAdversarialTests(ProviderCase):
    async def test_startup_failure_never_publishes_a_provider(self):
        self.inference.__aenter__.side_effect = RuntimeError("worker startup failed")
        with self.assertRaisesRegex(RuntimeError, "worker startup failed"):
            async with open_provider(self.deployment):
                self.fail("A failed worker must not publish a provider")
        self.inference.assert_not_awaited()

    async def test_batch_construction_failure_retires_the_started_process(self):
        self.inference.error_policy = ErrorPolicy(max_attempts=2)
        with self.assertRaisesRegex(ValueError, "configure one attempt"):
            async with open_provider(self.deployment):
                self.fail("Invalid batching must not publish a provider")
        self.assertFalse(self.started)
        self.inference.__aexit__.assert_awaited_once()
