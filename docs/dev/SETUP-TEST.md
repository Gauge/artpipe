---
audience: dev
covers: [setup.lock.json, tools/artpipe/setup_tools.py, tools/artpipe/setup_runtime.py, eval/artpipe/test_setup.py]
verified: 4f35f1ff4
---
# Setup validation
Read when: testing a change to installed tool requirements.

Run `./art setup --help` to check the supported setup stages. For a pin change use [Updating pinned tools](process/RELEASE-TOOLS.md). Review the effective runtime with `./art config`. Exercise the feature that needs the tool and check that the launch environment resolves the expected interpreter and executable.

  Change pins only through `./art comfy` with isolated tests. <!-- policy -->
