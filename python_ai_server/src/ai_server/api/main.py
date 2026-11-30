import time

from ai_server.llm.ollama_chat import (BASE_OPTIONS, NOT_IN_DOC,
                                       build_messages, chat_raw, makeDedentStr)
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()

class QueryRequest(BaseModel):
    question: str
    
class QueryResponse(BaseModel):
    answer: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: int
    
FAKE_DOCS = [
    "달토끼 마을의 시장 이름은 별이다. 마을 인구는 12명이다.",
    "철수와 영희는 소꿉친구이다. 철수는 학교를 1년 일찍 입학했다.",
    "영준이의 키는 174cm 이다. 몸무게는 82kg 이다.",
]
RULE = makeDedentStr(f"""
    문서에 있는 내용으로만 답하라.
    문서에 없으면 "{NOT_IN_DOC}"라고 답하라.
""")
LAYOUT = "B"

def fake_retrieve(question: str) -> list[str]:
    return FAKE_DOCS

@app.get("/api/v1/health")
def health():
    return {"status": "ok"}

@app.post("/api/v1/rag/query")
def rag_query(req: QueryRequest):
    start = time.perf_counter()
    docs = fake_retrieve(req.question)
    messages = build_messages(LAYOUT, RULE, docs, req.question)
    res = chat_raw(messages, BASE_OPTIONS)
    latency_ms = int((time.perf_counter() - start) * 1000)
    return QueryResponse(
        answer=res["message"]["content"],
        model=res["model"],
        input_tokens=res["prompt_eval_count"],
        output_tokens=res["eval_count"],
        latency_ms=latency_ms
    )