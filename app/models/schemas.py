from pydantic import BaseModel, Field, field_validator
from typing import List, Optional, Union

JURISDICTIONS = ["Nigeria", "United Kingdom", "United States", "Canada", "Australia", "General"]

class AskRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=128)
    question: str = Field(min_length=1, max_length=8000)
    jurisdiction: Optional[str] = "General"
    document_id: Optional[str] = Field(default=None, max_length=64)

    @field_validator("jurisdiction")
    @classmethod
    def valid_jurisdiction(cls, value):
        if value is not None and value not in JURISDICTIONS:
            raise ValueError("Unsupported jurisdiction.")
        return value

class SourceReference(BaseModel):
    label: str
    document_id: Optional[str] = None
    page: Optional[int] = None
    excerpt: str

class AskResponse(BaseModel):
    answer: str
    sources: List[Union[SourceReference, str]]
    intent_score: float = 0.0
    confidence: str = "Medium"

class AnalyseRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=128)
    jurisdiction: Optional[str] = "General"
    document_id: Optional[str] = Field(default=None, max_length=64)

    @field_validator("jurisdiction")
    @classmethod
    def valid_analysis_jurisdiction(cls, value):
        if value is not None and value not in JURISDICTIONS:
            raise ValueError("Unsupported jurisdiction.")
        return value

class AnalyseResponse(BaseModel):
    risks: List[dict]
    summary: str
    jurisdiction: str

class GenerateRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=128)
    document_type: str = Field(min_length=1, max_length=100)
    details: str = Field(min_length=1, max_length=12000)
    jurisdiction: Optional[str] = "General"

    @field_validator("jurisdiction")
    @classmethod
    def valid_generation_jurisdiction(cls, value):
        if value is not None and value not in JURISDICTIONS:
            raise ValueError("Unsupported jurisdiction.")
        return value

class GenerateResponse(BaseModel):
    document: str
    document_type: str
    jurisdiction: str
