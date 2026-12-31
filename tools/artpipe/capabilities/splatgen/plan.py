FILES = {"model": "triposplat_fp16.safetensors", "decoder": "triposplat_vae_decoder_fp16.safetensors",
         "vision": "dino_v3_vit_h_bf16.safetensors", "vae": "klein-4b-vae.safetensors",
         "matte": "birefnet.safetensors"}


def weights(step, locks):
    """Pinned rows of the files the graph loads."""
    by_name = {row["path"].rsplit("/", 1)[-1]: row for row in locks}
    return [by_name[name] for name in FILES.values()]


def validate(step):
    if step["gaussians"] % 32:
        raise ValueError("gaussians must be a multiple of 32")
