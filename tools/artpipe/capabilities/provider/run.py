"""Execute a configured provider using the subprocess protocol."""

import json

import art_config
from paths import contained
from user_extensions import invalid_reply, invoke, provider_for


def run(step, dest, resolve, render):
    cfg = art_config.load()
    endpoint, ext, _ = provider_for(step, cfg)
    files = [str(resolve(path)) for path in step.get("files", ())]
    result = invoke(ext, {"role": "generate", "block": step["block"], "request": step["request"],
                          "seed": step["seed"], "files": files, "save": step["save"]},
                    cfg=cfg, endpoint=endpoint, output_dir=dest, timeout=endpoint.get("timeout"))
    if (not isinstance(result.get("files"), list) or sorted(result["files"], key=str) != sorted(step["save"]) or any(
            not contained(dest, leaf).is_file() for leaf in step["save"])):
        raise invalid_reply(ext, "expected the declared files in the run directory")
    report = dest / "provider.json"
    with report.open("x", encoding="utf-8") as stream:
        json.dump({"extension": ext.record(), "endpoint": endpoint["name"],
                   "block": step["block"], "files": result["files"]}, stream)
        stream.write("\n")
    return report
