"""CI-only deterministic embedding stub. Not an AI model or a quality test."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json

class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path != "/v1/embeddings":
            self.send_error(404)
            return
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        inputs = request["input"]
        if isinstance(inputs, str):
            inputs = [inputs]
        # Unit vector is deliberately identical for every input. This checks request
        # shape, 1024-dimensional indexing and transport, NOT semantic similarity.
        vector = [1.0] + [0.0] * 1023
        result = json.dumps({"object": "list", "model": request["model"],
                             "data": [{"object": "embedding", "index": i, "embedding": vector}
                                      for i in range(len(inputs))]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(result)))
        self.end_headers()
        self.wfile.write(result)

if __name__ == "__main__":
    ThreadingHTTPServer(("0.0.0.0", 8001), Handler).serve_forever()
