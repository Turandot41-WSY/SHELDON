"""Exercise the team runner against a local Chat Completions server.

Call tree:
PlatformTest
|-- invoke -> team.main -> chat_backend -> Handler.do_POST
|-- test_switches -> inspect requests, stored files and offline replay
+-- test_inputs -> check selection, the input format and API errors
"""

import csv
import json
import os
import sys
import unittest
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SHARED = ROOT / "with-context/code"
sys.path[:0] = [
    str(ROOT),
    str(ROOT / "code/runner"),
    str(SHARED / "decisions"),
    str(SHARED),
]

import team
from backend import chat_backend
from inputs import APRACE_PATH, SARCASM_PATH, roster
from journal import write

KEY = "1_S11E16_170_u"


class Handler(BaseHTTPRequestHandler):
    """Reply with a fixed selection, observation or verdict to isolate the adapter."""

    def do_POST(self):
        """Keep the received request in memory for assertions."""
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.calls.append((self.path, self.headers["Authorization"], payload))
        text = payload["messages"][-1]["content"]
        reply = "One possible reading."
        if "Allowed digits:" in text:
            reply = "3"
        if "Reply Y for sarcastic" in text:
            reply = "Y"
        self.send_response(200)
        self.end_headers()
        self.wfile.write(
            json.dumps({"choices": [{"message": {"content": reply}}]}).encode()
        )

    def log_message(self, *args):
        """Suppress the local HTTP access log."""


class PlatformTest(unittest.TestCase):
    """Keep local test inputs and outputs in a temporary directory."""

    def setUp(self):
        """Start the test server with an isolated token and two edited ontologies."""
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.enterContext(patch.object(team, "ROOT", self.root))
        self.enterContext(
            patch.dict(os.environ, {"SHELDON_TEST_KEY": "local-test-value"})
        )
        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.server.calls = []
        self.addCleanup(self.server.server_close)
        worker = Thread(target=self.server.serve_forever, daemon=True)
        worker.start()
        self.addCleanup(self.server.shutdown)
        roles = json.loads(APRACE_PATH.read_text(encoding="utf-8"))
        roles["classes"][0]["description"] = "Example social definition."
        types = json.loads(SARCASM_PATH.read_text(encoding="utf-8"))
        types["binary_definition"]["text"] = "Example decision criterion."
        write(self.root / "social.json", roles)
        write(self.root / "types.json", types)
        (self.root / "question.txt").write_text(
            "Explain the reply.\n[next]\nDoes it express sarcasm?", encoding="utf-8"
        )

    def invoke(self, *args):
        """Capture the same command output a teammate sees."""
        out = StringIO()
        with redirect_stdout(out):
            team.main(list(args), configured=True)
        return out.getvalue()

    def run_clip(self, rdf, trace):
        """Use a custom prompt and model name, then read the output path."""
        self.server.calls.clear()
        text = f'''model = "local-chat"
endpoint = "http://127.0.0.1:{self.server.server_port}/v1/chat/completions"
api_key_env = "SHELDON_TEST_KEY"
prompt = "question.txt"
dataset = "context"
samples = "{KEY}"
aprace = "social.json"
sarcasm = "types.json"
rdf = {str(rdf).lower()}
trace = {str(trace).lower()}
'''
        (self.root / "start").mkdir(exist_ok=True)
        config = self.root / "start/experiment.toml"
        config.write_text(text, encoding="utf-8")
        self.assertIn("Explain the reply.", self.invoke("--preview"))
        self.assertFalse(self.server.calls)
        output = self.invoke()
        return Path(output.splitlines()[-1]).parent

    def test_switches(self):
        """Check model inputs, credential handling, file boundaries and replay."""
        for rdf in (False, True):
            for trace in (False, True):
                with self.subTest(rdf=rdf, trace=trace):
                    folder = self.run_clip(rdf, trace)
                    clip = folder / "clips" / KEY
                    calls = self.server.calls
                    self.assertEqual(len(calls), 2 + int(rdf))
                    for route, auth, payload in calls:
                        self.assertEqual(route, "/v1/chat/completions")
                        self.assertEqual(auth, "Bearer local-test-value")
                        self.assertEqual(payload["model"], "local-chat")
                    verdict = calls[-1][-1]
                    self.assertEqual(verdict["max_tokens"], 1)
                    text = verdict["messages"][-1]["content"]
                    self.assertIn("Example social definition.", text)
                    self.assertIn("Example decision criterion.", text)
                    self.assertIn("Explain the reply.", text)
                    self.assertIn("Think of it as a source", text)
                    self.assertEqual("E3 |" in text, rdf)
                    self.assertEqual("BERNADETTE" in text, not rdf)
                    self.assertEqual((clip / "graph.ttl").exists(), rdf)
                    self.assertEqual((clip / "steps.jsonl").exists(), trace)
                    self.assertEqual((clip / "review.md").exists(), trace)
                    if rdf:
                        graph = (clip / "graph.ttl").read_text(encoding="utf-8")
                        self.assertEqual("generatedBy" in graph, trace)
                    for path in folder.rglob("*"):
                        if path.is_file():
                            self.assertNotIn(b"local-test-value", path.read_bytes())
                    with (folder / "results.csv").open(encoding="utf-8") as file:
                        self.assertEqual(
                            next(csv.DictReader(file))["prediction"], "sarcastic"
                        )
                    if trace:
                        self.assertIn(
                            "1/1 decisions reproduced",
                            self.invoke("--audit", str(folder)),
                        )
                        self.assertEqual(len(calls), 2 + int(rdf))
                    else:
                        with self.assertRaisesRegex(ValueError, "trace disabled"):
                            self.invoke("--audit", str(folder))

    def test_inputs(self):
        """Reject a wrong dataset, unknown IDs and API keys in URLs."""
        path = self.root / "data.jsonl"
        row = {"key": KEY, "observations": {"speech": "Hello."}, "turns": []}
        write_line = json.dumps(row) + "\n"
        path.write_text(write_line, encoding="utf-8")
        self.assertEqual(list(roster("full", path)), [KEY])
        with self.assertRaisesRegex(ValueError, "wrong dataset"):
            roster("context", path)
        path.write_text(write_line.replace(KEY, "unknown"), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Unknown full clip"):
            roster("full", path)
        with self.assertRaisesRegex(ValueError, "without credentials"):
            chat_backend("test", "https://example.org/chat?key=invalid", "")


if __name__ == "__main__":
    unittest.main()
