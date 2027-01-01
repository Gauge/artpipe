---
audience: caller
covers: [tools/artpipe/main.py, tools/artpipe/choice.py, tools/artpipe/caller_files.py, tools/artpipe/runs.py]
verified: b176ee13d
---
# Use a local model as the calling agent
Read when: the agent that calls `./art` runs on the same computer as the pictures

Use an agent that can run shell commands and read and write files in the project. Start it with `AGENTS.md`. For a small model, give one result to plan at a time, name the first step if it struggles to choose, and use the short route, description and receipt. Give it image access for visual review or have a person review each result.

## Share one graphics card

The agent waits while a picture is drawn, so the two can take turns on a card. With llama.cpp's `llama-server`:

| Option | Why |
| --- | --- |
| `--sleep-idle-seconds 20` | Frees the card while the agent waits for a job. The next question loads the model again. |
| `--fit on` instead of a fixed `-ngl` | ComfyUI keeps its models on the card after a job. The model then takes what is free and puts the rest in main memory. With a fixed `-ngl` the server ends when the room is missing. |
| `--no-mmproj-offload` | Keeps the picture reader in main memory and saves about 1 GB on the card. |
| `--cache-ram 0` | The prompt cache can fill several GB of main memory, which picture jobs need. |
| `--jinja` | Needed for tool calls. |

`./art doctor --job NAME` tells whether a job fits beside the model. "Waiting for the card" or "waiting for main memory" is no fault: keep the run and ask with `./art status RUN --wait`.

## When the agent gets stuck

- A refused command carries its remedy: `next` for the command to run, `usage` for options, `valid` for names, `replace` for guide words such as `JOB`, `form` for settings.
- `./art status` lists the latest runs, `./art status JOB` shows the newest run of a saved job.
- In a saved job file only `steps` count. `briefs` records the order, so a change there does nothing.
- The warning "Nothing changed" means that the edit missed: correct the step and run it again.
- Use `./art describe KIND` for the short description. Ask for one field at a time when filling the brief.
- Let the agent open each picture before it reports. A finished run says that a file was made, not that it shows what was asked.
