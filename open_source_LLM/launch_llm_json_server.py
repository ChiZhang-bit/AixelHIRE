"""Launch a schema-constrained JSON server for AixelHIRE's open-source backbones."""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

from flask import Flask, jsonify, request

from open_source_LLM.model_registry import MODEL_SPECS, get_model_spec


LOGGER = logging.getLogger(__name__)
app = Flask(__name__)
json_model = None
tokenizer = None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Launch a JSON-constrained AixelHIRE LLM server")
    parser.add_argument("--model", choices=MODEL_SPECS, default="qwen-plus")
    parser.add_argument("--model-path", type=Path, help="Override the default models/<name> path")
    parser.add_argument("--port", type=int, help="Override the registered model port")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--cuda-visible-devices", default=None)
    parser.add_argument("--attention-implementation", default="flash_attention_2")
    return parser


def load_local_model(model_path: Path, attention_implementation: str) -> None:
    global json_model, tokenizer
    import outlines
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not model_path.exists():
        raise FileNotFoundError(f"Model directory does not exist: {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        attn_implementation=attention_implementation,
        trust_remote_code=True,
    ).eval()
    json_model = outlines.models.Transformers(model, tokenizer)


@app.route("/generate", methods=["POST"])
def generate():
    if tokenizer is None or json_model is None:
        return jsonify({"error": "Model is not loaded"}), 503
    data = request.get_json(silent=True) or {}
    prompt, schema = data.get("prompt", ""), data.get("schema")
    if not prompt:
        return jsonify({"error": "No prompt provided"}), 400
    if not isinstance(schema, dict):
        return jsonify({"error": "schema must be a JSON object"}), 400

    import outlines

    messages = [{"role": "user", "content": prompt}]
    formatted = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    temperature = max(float(data.get("temperature", 0.0)), 1e-5)
    sampler = outlines.samplers.multinomial(temperature=temperature)
    generator = outlines.generate.json(json_model, json.dumps(schema), sampler=sampler)
    return jsonify({"response": json.dumps(generator(formatted))})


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

