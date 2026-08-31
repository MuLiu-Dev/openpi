# Contributing

This repository is a downstream robot-training fork of
[Physical Intelligence's openpi](https://github.com/Physical-Intelligence/openpi). Changes to the G1/CRUZR adapters,
data conversion, and checkpoint write-throttling support are welcome here. General model and framework issues should be
reported to the upstream project.

Use the project in accordance with the [license](LICENSE). Do not commit datasets, model weights, credentials, robot
network configuration, or run logs. New robot integrations should include a portable command-line interface, a short
README, and tests that either use synthetic fixtures or skip cleanly when private data is unavailable.

Before opening a pull request, run:

```bash
uv run ruff check .
uv run ruff format --check .
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run pytest --strict-markers -m "not manual"
git diff --check
```

For a bug report, include the operating system, Python version, GPU/JAX versions, a minimal reproduction, and the full
traceback. Remove local filesystem paths, host names, IP addresses, tokens, and dataset contents before posting logs.
