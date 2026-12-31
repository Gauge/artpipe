"""Checks before a run."""


def validate(step):
    if not any(c.isalnum() for c in step["prompt"]):
        raise ValueError("prompt needs words, for example \"A person waves with the right hand\"")
    if len(step["prompt"]) > 1000:
        raise ValueError("Keep prompt below 1000 characters. The model knows one or two actions per clip")


def licence(step):
    """Shown per step in the plan."""
    return {
        "motion": {"engine": "Kimodo SOMA RP v1.2", "license": "NVIDIA Open Model License", "commercial_use": "yes",
                   "commercial_outputs": "yes"},
        "text": {"engine": "Llama 3 8B with LLM2Vec", "license": "Meta Llama 3 Community License",
                 "commercial_use": "conditional", "commercial_outputs": "conditional",
                 "notes": "Built with Meta Llama 3. A product that uses this step must show that line, keep the notice "
                          "and follow the acceptable use policy. Results may not improve other language models."},
    }


def needs(step):
    return {"group": step["device"], **({"commands": ["blender"]} if step.get("rig") else {})}


def outputs(step):
    return {"animated.glb": {"type": "glb", "deliver": True},
            "mapping.json": {"type": "json", "deliver": False}} if step.get("rig") else {}
