"""OpenAI-compatible native MLX embedding server."""

import argparse
import os
import time
from contextlib import asynccontextmanager
from typing import Literal

from .model import load_mlx_embedding_model

DEFAULT_MODEL_PATH = os.environ.get(
    "CODE_EMBEDDING_MODEL_PATH",
    os.environ.get(
        "JINA_CODE_MODEL_PATH",
        "/Users/kearm/.cache/huggingface/hub/"
        "models--jinaai--jina-code-embeddings-1.5b/"
        "snapshots/39aeb4fb9b60f930934c78ae5d749a46287c248a",
    ),
)
MODEL_NAME = os.environ.get(
    "CODE_EMBEDDING_MODEL_NAME",
    os.environ.get("JINA_CODE_MODEL_NAME", "code-embedding-model"),
)
_model = None


def get_model():
    global _model
    if _model is None:
        _model = load_mlx_embedding_model(DEFAULT_MODEL_PATH)
    return _model


def create_app():
    try:
        from fastapi import FastAPI, HTTPException
        from pydantic import BaseModel, Field
    except ImportError as error:  # pragma: no cover
        raise RuntimeError("install the 'mlx' optional dependency") from error

    class EmbeddingRequest(BaseModel):
        input: str | list[str]
        model: str = MODEL_NAME
        encoding_format: Literal["float"] = "float"
        input_type: Literal["query", "passage", "raw"] = Field(
            default="raw",
            description="Use query/passage to apply the artifact's retrieval prefix.",
        )

    @asynccontextmanager
    async def lifespan(_app):
        get_model()
        yield

    app = FastAPI(title="Calibrated Code Embeddings MLX", version="0.1.0", lifespan=lifespan)

    @app.get("/health")
    def health() -> dict[str, object]:
        model = get_model()
        return {
            "status": "healthy",
            "model": MODEL_NAME,
            "dimensions": model.dimensions,
            "runtime": "mlx",
        }

    @app.get("/v1/models")
    def models() -> dict[str, object]:
        return {"object": "list", "data": [{"id": MODEL_NAME, "object": "model"}]}

    @app.post("/v1/embeddings")
    def embeddings(request: EmbeddingRequest) -> dict[str, object]:
        if request.model != MODEL_NAME:
            raise HTTPException(status_code=404, detail=f"unknown model: {request.model}")
        texts = [request.input] if isinstance(request.input, str) else request.input
        if not texts:
            raise HTTPException(status_code=400, detail="input must not be empty")
        started = time.perf_counter()
        batch = get_model().encode(texts, input_type=request.input_type)
        return {
            "object": "list",
            "data": [
                {"object": "embedding", "embedding": vector, "index": index}
                for index, vector in enumerate(batch.vectors)
            ],
            "model": MODEL_NAME,
            "usage": {"prompt_tokens": batch.token_count, "total_tokens": batch.token_count},
            "latency_ms": (time.perf_counter() - started) * 1000,
        }

    return app


app = create_app()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=1235)
    args = parser.parse_args()
    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
