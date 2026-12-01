"""Read ordered endpoint files; delegate credentials and chat to the SDK.

A filename's numeric prefix controls fallback order. The TOML and referenced
sibling files remain together in the selected provider's interpreter directory.
Startup captures each file once; this is not an atomic multi-file snapshot.
"""

from itertools import islice
from pathlib import Path
import tomllib

from provider_core.interpreter_settings import InterpreterSettings
from provider_core.startup_file import read_startup_file


def load_interpreter_settings(configuration):
    directory = Path(configuration["directory"])
    entries = tuple(islice(directory.iterdir(), 33))
    selected = sorted(path for path in entries if path.suffix == ".toml")
    if len(entries) > 32 or not 1 <= len(selected) <= 4:
        raise ValueError("Cannot load provider interpreter: select one to four TOML endpoints in a directory containing at most 32 entries.")
    endpoints = []
    for path in selected:
        endpoint = tomllib.loads(read_startup_file(path, maximum_bytes=65536).decode("utf-8"))
        for field in ("key_file", "ca_file"):
            if field not in endpoint:
                continue
            reference = endpoint[field]
            if not isinstance(reference, str) or not reference or Path(reference).name != reference or reference in {".", ".."}:
                raise ValueError(f"Cannot load provider interpreter: {field=} must name a sibling file.")
            endpoint[field] = str(directory / reference)
        endpoints.append(dict(configuration_id=path.stem, **endpoint))
    settings = InterpreterSettings.from_config({
        "endpoints": endpoints, "policy": configuration["policy"],
        "transport": configuration["transport"],
    })
    return settings
