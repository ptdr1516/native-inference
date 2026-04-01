import time
import uuid
import logging
import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="vLLM FastAPI Wrapper")

# 🔥 Upgraded to modern chat completions API
VLLM_API_URL = "http://localhost:8000/v1/chat/completions"


class GenerateRequest(BaseModel):
    prompt: str
    max_tokens: int = 200
    temperature: float = 0.7


@app.on_event("startup")
async def startup_event():
    # Persistent HTTP client (IMPORTANT for performance under concurrency)
    app.state.client = httpx.AsyncClient(
        timeout=httpx.Timeout(connect=5.0, read=120.0)
    )

    app.state.model_name = "unknown"

    try:
        resp = await app.state.client.get("http://localhost:8000/v1/models")
        resp.raise_for_status()
        models = resp.json().get("data", [])
        if models:
            app.state.model_name = models[0]["id"]
            logger.info(f"Connected to vLLM. Model: {app.state.model_name}")
    except Exception as e:
        logger.warning(f"Could not fetch model from vLLM: {e}")


@app.on_event("shutdown")
async def shutdown_event():
    await app.state.client.aclose()


@app.post("/generate")
async def generate(req: GenerateRequest):
    request_id = str(uuid.uuid4())
    start_time = time.time()

    # Reformatted payload payload for the /chat/completions specification
    payload = {
        "model": app.state.model_name,
        "messages": [{"role": "user", "content": req.prompt}],
        "max_tokens": req.max_tokens,
        "temperature": req.temperature,
        "stream": False
    }

    try:
        resp = await app.state.client.post(VLLM_API_URL, json=payload)
        resp.raise_for_status()

        data = resp.json()
        generated_text = data["choices"][0]["message"]["content"]

        latency = time.time() - start_time

        # Basic token estimation (cheap but useful)
        input_tokens = len(req.prompt.split())
        output_tokens = len(generated_text.split())

        logger.info(
            f"[{request_id}] latency={latency:.3f}s "
            f"in_tokens={input_tokens} out_tokens={output_tokens}"
        )

        return {
            "request_id": request_id,
            "latency_sec": round(latency, 4),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "response": generated_text.strip()
        }

    except httpx.HTTPStatusError as e:
        logger.error(f"[{request_id}] vLLM HTTP error: {e.response.text}")
        raise HTTPException(status_code=502, detail="Upstream model error")

    except Exception as e:
        logger.error(f"[{request_id}] Internal error: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal server error")


@app.get("/health")
async def health():
    return {"status": "ok"}
