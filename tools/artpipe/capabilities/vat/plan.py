import model_exchange

needs = model_exchange.needs
outputs = model_exchange.outputs


def validate(step):
    model_exchange.validate(step)
    if step["fps"] <= 0 or len(step["meshes"]) < 2:
        raise ValueError("Supply at least two frames and a positive fps")
