"""Process-local opt-outs. Keep downloads and offline mode separate from reporting."""

import os

REPORTING_OFF = {
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "HF_HUB_DISABLE_UPDATE_CHECK": "1",
    "ORT_DISABLE_TELEMETRY": "1",  # 1DS reads this at initialization, before the Python API can run.
    "ALBUMENTATIONS_NO_TELEMETRY": "1",
}


def disable_reporting():
    """Call before importing third-party packages in a standalone entry point."""
    os.environ.update(REPORTING_OFF)


def load_onnxruntime():
    """Keep the optional import lazy and safe even for independently loaded plugins and suites."""
    disable_reporting()
    import onnxruntime

    return onnxruntime
