"""Launch a text-generation server for Llama-4-Scout or Qwen-3.5-Plus."""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

from flask import Flask, jsonify, request

from open_source_LLM.model_registry import MODEL_SPECS, get_model_spec


LOGGER = logging.getLogger(__name__)
app = Flask(__name__)
tokenizer = None
model = None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Launch a AixelHIRE local LLM server")
    parser.add_argument("--model", choices=MODEL_SPECS, default="qwen-plus")
    parser.add_argument("--model-path", type=Path, help="Override the default models/<name> path")
    parser.add_argument("--port", type=int, help="Override the registered model port")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--cuda-visible-devices", default=None)
    parser.add_argument("--attention-implementation", default="flash_attention_2")
    return parser


def load_local_model(model_path: Path, attention_implementation: str) -> None:
    global model, tokenizer
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not model_path.exists():
        raise FileNotFoundError(f"Model directory does not exist: {model_path}")
    LOGGER.info("Loading model from %s", model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        attn_implementation=attention_implementation,
        trust_remote_code=True,
    ).eval()


@app.route("/generate", methods=["POST"])
def generate():
    if tokenizer is None or model is None:
        return jsonify({"error": "Model is not loaded"}), 503
    data = request.get_json(silent=True) or {}
    prompt = data.get("prompt", "")
    if not prompt:
        return jsonify({"error": "No prompt provided"}), 400

    max_new_tokens = int(data.get("max_new_tokens", data.get("max_length", 8192)))
    temperature = float(data.get("temperature", 0.0))
    do_sample = bool(data.get("do_sample", temperature > 0.0))
    messages = [{"role": "user", "content": prompt}]
    formatted_prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(formatted_prompt, return_tensors="pt").to(model.device)
    generation_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": tokenizer.pad_token_id,
    }
    if do_sample:
        generation_kwargs.update({
            "temperature": max(temperature, 1e-5),
            "top_k": int(data.get("top_k", 50)),
            "top_p": float(data.get("top_p", 1.0)),
        })
    outputs = model.generate(
        inputs.input_ids,
        attention_mask=inputs.attention_mask,
        **generation_kwargs,
    )
    generated = outputs[0, inputs.input_ids.shape[-1]:]
    return jsonify({"response": tokenizer.decode(generated, skip_special_tokens=True)})


def main() -> None:
    args = build_parser().parse_args()
    spec = get_model_spec(args.model)
    model_path = (args.model_path or spec["path"]).resolve()
    port = args.port or int(spec["port"])
    if args.cuda_visible_devices is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.cuda_visible_devices
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    LOGGER.info("Backbone: %s (%s)", spec["paper_name"], args.model)
    load_local_model(model_path, args.attention_implementation)
    app.run(host=args.host, port=port)


if __name__ == "__main__":
    main()

