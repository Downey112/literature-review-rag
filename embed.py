"""
embed.py
--------
Turns passages and questions into vectors, so the chat can find the passages
that fit a question. Same model as before (all-MiniLM-L6-v2) with the same
results, without PyTorch: about 100 MB of memory instead of 750 MB.
"""

from langchain_core.embeddings import Embeddings

from onnx_models import model_inputs, open_model

REPO = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
FILES = {
    "onnx/model.onnx": "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452",
    "tokenizer.json": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
}
MAX_TOKENS = 256  # the length this model was made for
BATCH = 16


class MiniLM(Embeddings):
    def __init__(self, session, tokenizer):
        self._session = session
        self._tokenizer = tokenizer

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        import numpy as np

        # Texts of similar length go together, so short ones aren't padded.
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        vectors = [None] * len(texts)
        for start in range(0, len(order), BATCH):
            batch = order[start : start + BATCH]
            coded = self._tokenizer.encode_batch([str(texts[i]) for i in batch])
            words = self._session.run(None, model_inputs(self._session, coded))[0]
            mask = np.array([c.attention_mask for c in coded])[..., None]
            means = (words * mask).sum(1) / mask.sum(1)
            means /= np.linalg.norm(means, axis=1, keepdims=True)
            for i, vector in zip(batch, means):
                vectors[i] = vector.tolist()
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


def load() -> MiniLM:
    session, tokenizer = open_model(REPO, REVISION, FILES)
    tokenizer.enable_truncation(MAX_TOKENS)
    tokenizer.enable_padding()
    return MiniLM(session, tokenizer)
