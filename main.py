"""Local deployment: `uvicorn app.main:app --reload`, then open http://127.0.0.1:8000/docs"""
from typing import Optional
from fastapi import FastAPI
from pydantic import BaseModel
from src.model import assign

app = FastAPI(title="Broadband market segmenter", version="1.0")

class Market(BaseModel):
    fixed_per100: float; cable_share: Optional[float] = None; fibre_share: float; wireless_per100: float
    d_fixed_per100: float; d_fibre_per100: float; d_wireless_per100: float

@app.get("/health")
def health(): return {"status": "ok"}

@app.post("/assign")
def assign_segment(m: Market): return assign(m.model_dump())
