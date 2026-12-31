---
audience: dev
covers: [tools/artpipe/capabilities/cast/, tools/artpipe/capabilities/dialoguebank/, tools/artpipe/capabilities/isolate/, tools/artpipe/capabilities/transcriptalign/, tools/artpipe/capabilities/voice/, tools/artpipe/qvoice.py]
verified: 33f852f9c
---
# Speech memory measurements
Read when: checking or updating a speech resource declaration.

Use the manifest and planning hook of the selected capability to find the declared budget. Voice and dialogue bank can have different needs by engine. Select the same backend and input shape when comparing measurements.

Record the sum of resident memory across the process tree. For GPU work, specify whether VRAM measures the worker processes or the entire device. Record clip length, channel count, engine and whether weight loading is included. Leave room for decoding, resampling and, where applicable, transcription or phonemization. See [Memory declarations and measurements](MEMORY-NEEDS.md).
