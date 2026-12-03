"""Check provider endpoint composition without entering model or service scopes."""

from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from provider_core.interpreter_settings import InterpreterSettings, read_interpreter_endpoints
import main as provider_main


class ProviderInterpreterConfigurationTests(unittest.IsolatedAsyncioTestCase):
    async def test_check_config_uses_real_sdk_endpoint_reader_and_settings(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            endpoint_directory = root / "interpreters"
            endpoint_directory.mkdir(mode=0o700)

            for name, model, key in (
                ("10-secondary", "secondary-fixture", "secondary-key"),
                ("00-primary", "primary-fixture", "primary-key"),
            ):
                key_path = endpoint_directory / f"{name}.key"
                key_path.write_text(key, encoding="ascii")
                key_path.chmod(0o600)
                (endpoint_directory / f"{name}.toml").write_text(
                    f'model = "{model}"\n'
                    'url = "https://interpreter.example.test/v1/chat/completions"\n'
                    f'key_file = "{name}.key"\n',
                    encoding="utf-8",
                )

            deployment = {
                "logging": {"level": "INFO"},
                "diagnostics": {"operator": ["public", "operator"], "job": ["public"], "model": ["public"]},
                "api": {},
                "shared": {"project": "test-delivery", "gid": 1000},
                "interpreter": {
                    "directory": str(endpoint_directory),
                    "policy": {
                        "interpretation_budget_seconds": 30,
                        "reject_combined_messages_and_tools_over_bytes": 32768,
                        "end_model_visit_after_turns": 4,
                        "end_model_visit_after_rejections": 2,
                        "total_http_attempts_per_turn": 1,
                        "connection_timeout_seconds": 3,
                        "retain_history_up_to_bytes": 262144,
                        "retain_history_up_to_records": 12,
                    },
                    "transport": {"retirement_seconds": 2, "request_bytes": 65536, "response_bytes": 32768},
                },
                "offering": {"analysis_kind": "multiplets_from_1h_spectrum"},
                "service": {
                    "lifetime_directory": str(root / "lifetime"),
                    "maximum_preparations": 1,
                    "allowed_job_states": ["open"],
                    "limits": {
                        "maximum_attempts": 4, "maximum_control_bytes": 524288,
                        "maximum_pending_terminal_bytes": 524288, "maximum_input_bytes": 262144,
                    },
                    "policy": {
                        "feed_seconds": 1, "hello_seconds": 60, "observation_seconds": 1,
                        "drain_retry_seconds": 2, "settle_seconds": 2,
                    },
                    "delivery_retry": {"initial_seconds": 1, "max_seconds": 2},
                    "observation_recovery": {"gap_seconds": 10, "backoff_max_seconds": 2},
                    "condition_recovery": {"window_seconds": 10, "backoff_max_seconds": 2},
                },
            }
            configuration_path = root / "provider.toml"
            configuration_path.write_bytes(b"fixture configuration")

            observed_endpoints = []
            observed_settings = []

            def read_endpoints(directory):
                endpoints = read_interpreter_endpoints(directory)
                observed_endpoints.append(endpoints)
                return endpoints

            def open_application(_deployment, *, clients, interpreter_settings, load_reporting):
                self.assertIsNotNone(clients)
                observed_settings.append(interpreter_settings)
                return object()

            with patch.object(provider_main, "tomllib", SimpleNamespace(loads=lambda _text: deployment)), patch.object(
                provider_main.ProviderClients, "from_config", return_value=SimpleNamespace(provider_ref="provider:fixture")
            ), patch.object(provider_main, "read_interpreter_endpoints", side_effect=read_endpoints), patch.object(
                provider_main, "open_application", side_effect=open_application
            ), patch.object(provider_main, "ProviderLifetime") as lifetime, patch.object(
                provider_main, "serve_provider"
            ) as serve_provider:
                await provider_main.serve(config=configuration_path, check_config=True)

            self.assertEqual(1, len(observed_endpoints))
            self.assertEqual(1, len(observed_settings))
            self.assertEqual(
                ["00-primary", "10-secondary"],
                [endpoint["configuration_id"] for endpoint in observed_endpoints[0]],
            )
            self.assertIsInstance(observed_settings[0], InterpreterSettings)
            self.assertEqual(2, len(observed_settings[0].services))
            lifetime.assert_called_once()
            serve_provider.assert_not_called()
