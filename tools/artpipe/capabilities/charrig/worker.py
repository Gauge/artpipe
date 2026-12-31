"""The step in a process of its own: only there may helpers be forked safely."""

import json
import sys
from pathlib import Path

import cv2

from . import run

if __name__ == "__main__":
    run.quiet()
    cv2.setNumThreads(1)
    run.make(json.load(sys.stdin), Path(sys.argv[1]))
