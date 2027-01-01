"""A small OpenAI-compatible chat endpoint for a Hugging Face image-text-to-text model, for hosts with little GPU memory.

It exists to run benches against vision-language models that have no llama.cpp or vLLM build (for example Molmo 3) on an
8 GB card: the weights load in bf16, 8-bit or 4-bit (bitsandbytes), the vision tower stays in bf16, and one request runs at a time.
Only POST /v1/chat/completions (text and image_url parts, data URLs or file paths) and GET /v1/models are served. It binds to
127.0.0.1 unless --host says otherwise; reach it through an SSH tunnel. No key is checked: do not expose it.

  python -I serve_hf_vlm.py --model DIR [--name NAME] [--bits 4|8|16] [--quant-head] [--port 8090] [--max-crops 8]

Run it from an environment with torch, transformers (5.26 or newer for Molmo 3), accelerate, bitsandbytes, pillow, fastapi and uvicorn.
Decoding is greedy whatever the request's temperature; max_tokens caps the new tokens. chat_template_kwargs is ignored (Molmo 3 has no thinking mode).
"""
from __future__ import annotations

import argparse, base64, io, json, threading, time
from pathlib import Path

if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
    from startup_env import disable_reporting
    disable_reporting()

try:   # resolved by name when FastAPI reads the handler's annotations; the tests run without it
    from fastapi import Request
except ImportError:
    Request = None


def build_messages(raw):
    """OpenAI messages -> the processor's chat format; returns (messages, pil images)."""
    from PIL import Image
    images, out = [], []
    for m in raw:
        c = m.get("content")
        if isinstance(c, str):
            out.append({"role": m["role"], "content": [{"type": "text", "text": c}]}); continue
        parts = []
        for p in c or []:
            if p.get("type") == "text":
                parts.append({"type": "text", "text": p["text"]})
            elif p.get("type") == "image_url":
                u = p["image_url"]["url"] if isinstance(p["image_url"], dict) else p["image_url"]
                im = Image.open(io.BytesIO(base64.b64decode(u.split(",", 1)[1]))) if u.startswith("data:") else Image.open(u)
                im = im.convert("RGB"); images.append(im); parts.append({"type": "image", "image": im})
        out.append({"role": m["role"], "content": parts})
    return out, images


def load(model_dir, bits, max_crops, quant_head=False, gpu_gib=0):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
    proc = AutoProcessor.from_pretrained(model_dir, max_crops=max_crops)
    kw = {"dtype": torch.bfloat16, "device_map": {"": 0}}
    if gpu_gib:   # keep that many GiB of weights on the GPU and stream the rest from RAM on every forward pass (slow, full precision)
        kw["device_map"] = "auto"; kw["max_memory"] = {0: f"{gpu_gib}GiB", "cpu": "14GiB"}
    if bits in (4, 8):
        skip = ["vision_backbone", "vision_tower", "image_projector", "image_pooling_2d", "point", "segment", "ln_f"] + ([] if quant_head else ["lm_head"])
        kw["quantization_config"] = (BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, llm_int8_skip_modules=skip)
                                     if bits == 4 else BitsAndBytesConfig(load_in_8bit=True, llm_int8_skip_modules=skip))
    model = AutoModelForImageTextToText.from_pretrained(model_dir, **kw).eval()
    return model, proc


def make_app(model, proc, name, bits):
    import torch
    from fastapi import FastAPI
    from fastapi.responses import JSONResponse
    app, lock = FastAPI(), threading.Lock()

    @app.get("/v1/models")
    def models():
        return {"object": "list", "data": [{"id": name, "object": "model", "bits": bits}]}

    @app.post("/v1/chat/completions")
    async def chat(req: Request):
        body = await req.json()
        msgs, _ = build_messages(body["messages"])
        limit = int(body.get("max_tokens") or body.get("max_completion_tokens") or 512)

        def work():
            with lock, torch.inference_mode():
                inputs = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
                                                  processor_kwargs={"return_metadata": True})
                inputs.pop("video_metadata", None)
                inputs = inputs.to(model.device)
                n_in = int(inputs["input_ids"].shape[1])
                out = model.generate(**inputs, max_new_tokens=limit, do_sample=False, return_dict_in_generate=True)
                ids = out.sequences[:, n_in:]
                text = proc.decode(ids[0], skip_special_tokens=True)
                return text, n_in, int(ids.shape[1]), bool(ids.shape[1] >= limit)
        import anyio
        try:
            text, n_in, n_out, cut = await anyio.to_thread.run_sync(work)
        except Exception as e:   # one bad request must not kill the server
            torch.cuda.empty_cache()
            return JSONResponse({"error": {"message": f"{type(e).__name__}: {str(e)[:300]}"}}, status_code=500)
        return {"id": f"chat-{int(time.time() * 1000)}", "object": "chat.completion", "model": name,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "length" if cut else "stop"}],
                "usage": {"prompt_tokens": n_in, "completion_tokens": n_out, "total_tokens": n_in + n_out}}
    return app


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, help="local checkpoint folder")
    ap.add_argument("--name", help="model id the endpoint reports (default: the folder name)")
    ap.add_argument("--bits", type=int, choices=(4, 8, 16), default=16)
    ap.add_argument("--host", default="127.0.0.1"); ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--quant-head", action="store_true", help="also quantise lm_head (saves about 0.9 GB on an 8B model; the default keeps it in bf16)")
    ap.add_argument("--gpu-gib", type=int, default=0, help="with --bits 16: weights allowed on the GPU in GiB, the rest stays in RAM and is streamed per step")
    ap.add_argument("--max-crops", type=int, default=8, help="image tiles per image (Molmo 3 default 8, its official evals use 24)")
    a = ap.parse_args()
    import uvicorn
    model, proc = load(a.model, a.bits, a.max_crops, a.quant_head, a.gpu_gib)
    import torch
    print(json.dumps({"loaded": a.model, "bits": a.bits, "quant_head": a.quant_head, "gpu_gib": a.gpu_gib, "gpu_mib": round(torch.cuda.memory_allocated() / 2**20)}), flush=True)
    uvicorn.run(make_app(model, proc, a.name or Path(a.model).name, a.bits), host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
