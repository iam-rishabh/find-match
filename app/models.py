from pydantic import BaseModel
from typing import Literal

class Message(BaseModel):
    role : Literal["user", "assistant"]
    content = str


class ChatRequest(BaseModel):
    messages: list[Message]

class Reccomendation(BaseModel):
    name : str
    url : str
    test_type : str


class ChatResponse(BaseModel):
    reply : str
    recommendations : list[Recommendation]
    end_of_conversation : bool