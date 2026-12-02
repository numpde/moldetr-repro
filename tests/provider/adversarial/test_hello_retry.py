"""MolDeTr retries only an SDK-authorized fresh Hello publication."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from provider_core.api_errors import ApiFailure
import main as provider_main


class HelloRetryPolicyTests(unittest.TestCase):
    def test_authorized_failure_returns_the_configured_retry_delay(self):
        failure = ApiFailure("hello", "fixture transient timeout")
        api = SimpleNamespace(can_refresh_hello=Mock(return_value=True))
        retry = provider_main.new_hello_retry_policy(api, retry_seconds=30)

        self.assertEqual(retry(failure), 30)
        api.can_refresh_hello.assert_called_once_with(failure)

    def test_refused_failure_is_raised_unchanged(self):
        failure = ApiFailure("hello", "fixture publication refused")
        api = SimpleNamespace(can_refresh_hello=Mock(return_value=False))
        retry = provider_main.new_hello_retry_policy(api, retry_seconds=30)

        with self.assertRaises(ApiFailure) as caught:
            retry(failure)

        self.assertIs(caught.exception, failure)
        api.can_refresh_hello.assert_called_once_with(failure)
