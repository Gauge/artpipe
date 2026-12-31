"""TinyCLIP prompt and style similarities."""

from functools import lru_cache

from fastdiag_onnx import assets, config, pixels, session


# The style phrases the --style scores compare against. They match the "styles" of the block
# bench recipe (eval/artpipe/blocks/corpus/recipe.json), which test_fastdiag pins; runtime code
# keeps its own copy so a tools-only export still scores styles.
STYLE_DESCRIPTIONS = {
    "photoreal": "realistic photograph, natural light, sharp focus",
    "semi_real": "semi-realistic digital painting, soft rendering",
    "painterly": "painterly oil painting, visible brush strokes",
    "cel_anime": "anime cel shading, clean dark outlines, flat two-tone shadows",
    "flat_vector": "flat vector illustration, solid colour shapes, no gradients, no texture",
    "line_art": "black ink line art on white paper, no colour, no shading fill",
    "pixel_art": "pixel art, low resolution sprite style, limited palette, crisp square pixels",
    "toon_3d": "3D toon render, smooth shading, soft studio lighting",
}


def style_descriptions():
    return dict(STYLE_DESCRIPTIONS)


@lru_cache(maxsize=1)
def _model():
    paths = assets("fastdiag-tinyclip", "model_quantized.onnx", "tokenizer.json", "preprocessor_config.json")
    if paths is None:
        return None
    try:
        from tokenizers import Tokenizer

        weights, vocab, processing = paths
        tokenizer = Tokenizer.from_file(str(vocab))
        tokenizer.enable_truncation(max_length=77)
        tokenizer.enable_padding(pad_id=49407, pad_token="<|endoftext|>")
        return session(weights), tokenizer, config(processing)
    except ImportError:
        return None


def scores(rgb, phrases):
    import numpy as np

    model = _model()
    if model is None:
        return None
    encoder, tokenizer, processing = model
    tokens = tokenizer.encode_batch(phrases)
    texts, images = encoder.run(["text_embeds", "image_embeds"], {
        "input_ids": np.array([t.ids for t in tokens], dtype=np.int64),
        "attention_mask": np.array([t.attention_mask for t in tokens], dtype=np.int64),
        "pixel_values": pixels(rgb, processing),
    })
    norm = np.linalg.norm(texts, axis=1) * np.linalg.norm(images[0])
    return np.clip((texts @ images[0]) / np.maximum(norm, 1e-8), -1.0, 1.0).tolist()
