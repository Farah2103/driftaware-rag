"""Public API request schema."""
from typing import Literal
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    mode: Literal["deterministic", "offline", "local_first", "cloud_first"] | None = None
