"""
onnx_models.py
--------------
Downloads and opens the two small models that run inside the app: the one that
finds passages (embed.py) and the one that checks statements (entail.py).

Both run on onnxruntime, which the app already needs for OCR. That takes about
a third of the memory of PyTorch, and free hosting has little to spare. Files
come from Hugging Face at a fixed version, and their checksums are checked.
"""

import hashlib


def _checked(path: str, expected: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        while block := file.read(1 << 20):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"unexpected contents in {path}")
    return path


def open_model(repo: str, revision: str, files: dict[str, str]):
    """(onnxruntime session, tokenizer) from {file name: sha256}: the .onnx
    model and its tokenizer.json. Raises if either can't be had."""
    import onnxruntime
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    paths = {
        name: _checked(hf_hub_download(repo, name, revision=revision), checksum)
        for name, checksum in files.items()
    }
    model = next(path for name, path in paths.items() if name.endswith(".onnx"))
    options = onnxruntime.SessionOptions()
    options.log_severity_level = 3
    options.enable_cpu_mem_arena = False  # gives memory back after a long passage
    options.enable_mem_pattern = False
    session = onnxruntime.InferenceSession(model, options, providers=["CPUExecutionProvider"])
    return session, Tokenizer.from_file(paths["tokenizer.json"])


def model_inputs(session, coded: list) -> dict:
    """Tokenizer output as the arrays this model asks for."""
    import numpy as np

    arrays = {
        "input_ids": [c.ids for c in coded],
        "attention_mask": [c.attention_mask for c in coded],
        "token_type_ids": [c.type_ids for c in coded],
    }
    wanted = {i.name for i in session.get_inputs()}
    return {k: np.array(v, dtype=np.int64) for k, v in arrays.items() if k in wanted}
