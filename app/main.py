from fastapi import FastAPI
from app.routers import chat

app = FastAPI(title="Assessment Agent", version="0.0.1")
app.include_router(chat.router)


@app.get("/health")
def health():
    return {"status" : "ok"}

    