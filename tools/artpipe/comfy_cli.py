"""One CLI namespace for ComfyUI environment and runtime commands."""

import importlib
from pathlib import Path


def add_parser(sub):
    parser = sub.add_parser("comfy", help="inspect and manage local ComfyUI")
    commands = parser.add_subparsers(dest="comfy_command", required=True)
    for name in ("comfy_env", "comfy_server", "comfy_sandbox", "comfy_apps"):
        if Path(__file__).with_name(name + ".py").is_file():
            module = importlib.import_module(name)
            before = set(commands.choices)
            module.add_commands(commands)
            for key in commands.choices.keys() - before:
                commands.choices[key].set_defaults(comfy_handler=module.command)


def command(args):
    return args.comfy_handler(args)
