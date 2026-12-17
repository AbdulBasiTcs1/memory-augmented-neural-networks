"""Terminal (Week 3) web app: FastAPI backend.

Serves the single page frontend and four JSON endpoints:

  POST /api/predict     {story, question,
                         model: proposed | lstm | gemini}
                        The gemini model is the random story mode:
                        facts are retrieved and answered in exactly
                        one word by Gemini when GEMINI_API_KEY is
                        set on the server, otherwise by the labelled
                        offline fallback. The key never reaches the
                        frontend.
                        Proposed returns prediction, confidence, latency
                        and the attention of all 3 hops over the story
                        sentences. The LSTM returns prediction, confidence
                        and latency, with attention null and an honest
                        note that it has no attention mechanism.
  GET  /api/samples     real test stories for the playground chips
  GET  /api/challenges  hard Task 2 and 3 test stories where the recorded
                        predictions show the LSTM wrong and the proposed
                        model right (cards run both models live)
  GET  /api/results     benchmark tables read from experiments/*.csv
  POST /api/chat        the offline project assistant widget

Run from the repo root:  python -m app.main
Then open http://127.0.0.1:8000
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.responses import FileResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from app import chatbot, services  # noqa: E402

STATIC = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="Memory Augmented Neural Networks: Terminal App",
    description="AIC380 Terminal, Week 3. Baseline vs Proposed, live.",
)


class PredictRequest(BaseModel):
    story: str = ""
    question: str = ""
    model: str = "proposed"


class ChatRequest(BaseModel):
    message: str = ""


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/gemini-status")
def gemini_status():
    return services.gemini_status()


@app.post("/api/predict")
def predict(req: PredictRequest):
    if req.model not in ("proposed", "lstm", "gemini"):
        raise HTTPException(
            status_code=400,
            detail="model must be 'proposed', 'lstm' or 'gemini'.",
        )
    try:
        if req.model == "gemini":
            sentences, warnings = services.validate_random_input(
                req.story, req.question)
        else:
            sentences, warnings = services.validate_input(
                req.story, req.question)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    try:
        if req.model == "proposed":
            result = services.predict_proposed(sentences, req.question.strip())
            result["model"] = "proposed"
            result["sentences"] = sentences[-services.MAX_SENTENCES:]
        elif req.model == "gemini":
            result = services.predict_gemini(sentences, req.question.strip())
            result["model"] = "gemini"
            result["sentences"] = sentences
        else:
            result = services.predict_lstm(sentences, req.question.strip())
            result["model"] = "lstm"
    except Exception as exc:  # model load or inference failure: plain message
        raise HTTPException(
            status_code=500,
            detail=f"The model could not run this input. ({type(exc).__name__})",
        ) from exc
    result["warnings"] = warnings
    return result


@app.get("/api/samples")
def samples():
    return {"samples": services.get_samples()}


@app.get("/api/challenges")
def challenges():
    return {"challenges": services.get_challenges()}


@app.get("/api/results")
def results():
    return services.get_results()


@app.post("/api/chat")
def chat(req: ChatRequest):
    return chatbot.answer(req.message)


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
