#!/usr/bin/env python3
"""DEMO ONLY: a tiny OpenAI-compatible server that 'answers' by quoting the first retrieved excerpt.

It lets you run the whole app (UI, upload, retrieval, citations) offline, with no API key:

    python scripts/fake_llm_server.py &
    # .env:  LLM_PROVIDER=openai  LLM_MODEL=demo  LLM_API_KEY=demo-not-a-real-key
    #        LLM_BASE_URL=http://127.0.0.1:9099/v1  EMBEDDING_PROVIDER=local

It is NOT a language model and does no reasoning. Never use it in production.
"""
import json
import re
from http.server import BaseHTTPRequestHandler, HTTPServer


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers.get("content-length", 0))))
        user = body["messages"][-1]["content"]
        match = re.search(r"\[Excerpt 1\]\n(.*?)(?:\n\n\[Excerpt 2\]|\n<<<END_EXCERPTS)", user, re.S)
        excerpt = " ".join(match.group(1).split()) if match else ""
        reply = {"answer": f"According to your document: {excerpt[:200]}", "support": "explicit", "used_sources": [1]}
        payload = json.dumps({"choices": [{"message": {"role": "assistant", "content": json.dumps(reply)}}]}).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    print("Fake LLM listening on http://127.0.0.1:9099/v1 (demo only)")
    HTTPServer(("127.0.0.1", 9099), Handler).serve_forever()
