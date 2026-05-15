from fastapi import APIRouter, HTTPException
from app.models import ChatRequest, ChatResponse
from app.pipeline import orchestrator

router = APIRouter()


@router.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest) -> ChatResponse:
    if not req.messages:
        raise HTTPException(status_code=400, detail="messages mmust not be empty")
    
    return await orchestrator.run(req.messages)