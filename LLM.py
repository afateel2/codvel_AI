import json
import hashlib
from fastapi import FastAPI, HTTPException
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
import ollama
import os
import time

DB_PATH = "./chroma_db"
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vector_db = Chroma(persist_directory=DB_PATH, embedding_function=embeddings)

def build_single_question_prompt(library, topic, difficulty, qtype, index, context_code):
    return f"""
SYSTEM ROLE:
You are a strict JSON generator.
Return ONLY one JSON object.
No explanations. No markdown.

TASK:
Generate ONE programming question.

CONSTRAINTS:
- Library: {library}
- Topic: {topic}
- Difficulty: {difficulty}
- Question Type: {qtype}
- questionIndex MUST be {index}

REFERENCE CODE:
{context_code}

SCHEMA:
{{
  "questionIndex": NUMBER,
  "questionType": "Multiple Choice | Multiple Response | Fill in the blank | True/False | Short Answer",
  "difficulty": "easy | medium | hard | extreme",
  "questionTopic": "STRING",
  "question": "STRING",
  "questionContent": "STRING",
  "correctAnswer": "STRING | STRING[]",
  "hints": ["STRING"],
  "timeToAnswer": NUMBER,
  "choices": ["STRING"] OPTIONAL
}}

RULES:
- Fill in the Blank uses "@"
- choices:
  - MC → 4
  - MR → 5
- No trivial or documentation-only questions
- Prefer reasoning or output prediction
- Output ONE JSON object ONLY
"""

QUESTION_PLAN = [
    ("easy", "Multiple Choice"),
    ("easy", "Multiple Choice"),
    ("easy", "Multiple Response"),
    ("easy", "Short Answer"),
    ("easy", "Multiple Response"),
    ("easy", "True/False"),
    ("medium", "Fill in the blank"),
    ("medium", "Multiple Response"),
    ("medium", "Short Answer"),
    ("hard", "Multiple Choice"),
    ("hard", "True/False"),
    ("extreme", "Fill in the blank"),
]


app = FastAPI()
def hash_question(q):
    base = f"{q['question']}|{q['correctAnswer']}"
    return hashlib.sha256(base.encode()).hexdigest()

def validate_question(q):
    required = [
        "questionIndex", "questionType", "difficulty",
        "questionTopic", "question", "questionContent",
        "correctAnswer", "hints", "timeToAnswer"
    ]
    for k in required:
        if k not in q:
            return False
    return True

@app.get("/generate")
async def generate_question(library: str, topic: str):
    startTime = time.time()

    results = vector_db.similarity_search(
        query=f"Python code for {topic} in {library}",
        k=16,
        filter={"$and": [{"library": library}, {"topic": topic}]}
    )

    if not results:
        raise HTTPException(status_code=404, detail="No code found.")

    context_code = "\n\n".join(doc.page_content for doc in results)

    questions = []
    seen_hashes = set()

    for idx, (difficulty, qtype) in enumerate(QUESTION_PLAN):
        attempts = 0

        while attempts < 3:
            prompt = build_single_question_prompt(
                library, topic, difficulty, qtype, idx, context_code
            )

            response = ollama.generate(
                model="llama3.1:8b",
                prompt=prompt,
                format="json",
                options={
                    "temperature": 0.15,
                    "num_ctx": 8192
                }
            )

            try:
                q = json.loads(response["response"])
            except Exception:
                attempts += 1
                continue

            if not validate_question(q):
                attempts += 1
                continue

            q_hash = hash_question(q)

            # Deduplicate within batch
            if q_hash in seen_hashes:
                attempts += 1
                continue

            # ----------------------------------------
            # FUTURE: Check Postgres (commented)
            # exists = check_question_exists(user_id, q_hash)
            # if exists:
            #     attempts += 1
            #     continue
            # ----------------------------------------

            seen_hashes.add(q_hash)
            questions.append(q)
            break

    print(f"Generated {len(questions)} questions in {time.time()-startTime:.2f}s")
    return questions

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
  