"""Build step: fetch the published ONNX graph and tokenizer, then quantize weights to int8."""

import os
import shutil

from huggingface_hub import hf_hub_download
from onnxruntime.quantization import QuantType, quantize_dynamic

model_id = os.environ.get("MODEL_ID", "BAAI/bge-small-en-v1.5")
out = os.environ.get("MODEL_DIR", "/models")
os.makedirs(out, exist_ok=True)
shutil.copy(hf_hub_download(model_id, "tokenizer.json"), f"{out}/tokenizer.json")
shutil.copy(hf_hub_download(model_id, "onnx/model.onnx"), f"{out}/model.onnx")
# Dynamic quantization: int8 weights, activations quantized per batch at run time.
# Same call as evaluation/chunking_bench/embed_onnx.py, where recall was measured.
quantize_dynamic(f"{out}/model.onnx", f"{out}/model_int8.onnx", weight_type=QuantType.QInt8)
print(sorted(os.listdir(out)))
