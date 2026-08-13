# app/main.py
import os
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from app.agent import create_rag_chain

app = FastAPI(title="Agentic RAG Demo (Local)", version="1.0.0")

rag_chain = None

class QuestionRequest(BaseModel):
    question: str

class QuestionResponse(BaseModel):
    answer: str
    sources: list[str]

@app.on_event("startup")
def startup_event():
    global rag_chain
    try:
        rag_chain = create_rag_chain()
        print("Successfully initialized Local Ollama RAG Chain!")
    except Exception as e:
        print(f"Error initializing RAG chain on startup: {e}")

@app.get("/health")
def health_check():
    return {"status": "healthy", "rag_initialized": rag_chain is not None}

@app.post("/ask", response_model=QuestionResponse)
def ask_question(request: QuestionRequest):
    global rag_chain
    if not rag_chain:
        try:
            rag_chain = create_rag_chain()
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to initialize chain: {str(e)}")

    try:
        result = rag_chain.invoke({"input": request.question})
        sources = [doc.page_content for doc in result.get("context", [])]
        return QuestionResponse(answer=result["answer"], sources=sources)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/", response_class=HTMLResponse)
def serve_ui():
    return """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <title>Agentic RAG Explorer (Local Ollama)</title>
        <style>
            body { font-family: sans-serif; background: #0f172a; color: #f8fafc; max-width: 800px; margin: 40px auto; padding: 20px; }
            h1 { color: #38bdf8; }
            textarea { width: 100%; height: 90px; padding: 12px; background: #1e293b; border: 1px solid #334155; color: #fff; border-radius: 6px; box-sizing: border-box; }
            button { background: #0284c7; color: white; border: none; padding: 12px 24px; font-weight: bold; border-radius: 6px; cursor: pointer; margin-top: 10px; }
            .card { background: #1e293b; border: 1px solid #334155; padding: 20px; border-radius: 8px; margin-top: 20px; }
            pre { background: #0f172a; padding: 12px; border-radius: 6px; overflow-x: auto; color: #94a3b8; }
        </style>
    </head>
    <body>
        <h1>Agentic RAG Explorer (Local Ollama)</h1>
        <p>Ask questions about model quantization, pruning, or tensor networks.</p>
        <textarea id="question" placeholder="e.g., How does INT8 quantization work?"></textarea>
        <br>
        <button onclick="sendQuery()">Ask Assistant</button>

        <div id="result" class="card" style="display:none;">
            <h3>Answer</h3>
            <p id="answerText"></p>
            <h4>Retrieved Context Sources</h4>
            <pre id="sourcesText"></pre>
        </div>

        <script>
            async function sendQuery() {
                const q = document.getElementById("question").value.trim();
                if (!q) return;
                
                document.getElementById("answerText").innerText = "Generating response locally with Llama 3.2...";
                document.getElementById("sourcesText").innerText = "";
                document.getElementById("result").style.display = "block";

                const res = await fetch("/ask", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ question: q })
                });

                const data = await res.json();
                if (res.ok) {
                    document.getElementById("answerText").innerText = data.answer;
                    document.getElementById("sourcesText").innerText = JSON.stringify(data.sources, null, 2);
                } else {
                    document.getElementById("answerText").innerText = "Error: " + (data.detail || "Request failed");
                }
            }
        </script>
    </body>
    </html>
    """