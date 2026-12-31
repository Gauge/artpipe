from paths import runtime_path


def validate(step):
    if step["fps"] <= 0:
        raise ValueError("fps must be positive")


def needs(step):
    lib = runtime_path("packages/manifold3d-3.2.1/manifold3d.cpython-312-x86_64-linux-gnu.so")
    return {"commands": [str(lib)]}
