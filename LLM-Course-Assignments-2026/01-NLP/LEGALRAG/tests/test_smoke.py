import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

from legal_rag.knowledge_graph import build_graph, neighborhood, open_graph
from legal_rag.qa import ModelError, ask, validated_sections
from legal_rag.retrieval import search
from legal_rag.store import build, graph, open_database, stats


def write_law(path, law_id, title, status, texts):
    articles = [{"id": f"{law_id}-{i}", "displayNumber": number, "text": text}
                for i, (number, text) in enumerate(texts, 1)]
    data = {"id": law_id, "title": title, "category": "法律", "status": status, "articles": articles}
    (path / f"{law_id}.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


class SmokeTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        laws = root / "laws"
        laws.mkdir()
        write_law(laws, "rent", "住房租赁条例", "effective", [
            ("第一条", "出租人收取押金应遵守合同法第一条、第二条及《虚构法》第二条。"),
            ("第一条", "出租人收取押金应遵守合同法第一条、第二条及《虚构法》第二条。"),
        ])
        write_law(laws, "contract", "中华人民共和国合同法", "effective", [
            ("第一条", "当事人应当依约返还押金。"), ("第二条", "当事人应履行合同约定。"),
            ("第一条之一", "约定应当明确。"),
        ])
        write_law(laws, "pending", "未生效法", "pending", [("第一条", "开头")])
        self.database = root / "index.sqlite3"
        build(root, self.database, minimum=1)
        self.db = open_database(self.database)
        self.addCleanup(self.db.close)

    def test_import_search_and_graph(self):
        self.assertEqual(stats(self.db)["articles"], 4)
        self.assertEqual(search(self.db, "《合同法》第1条之一")[0]["id"], "contract-3")
        self.assertEqual(search(self.db, "《虚构法》第一条"), [])
        self.assertEqual(search(self.db, "液态水在出租人气压下沸点是多少"), [])
        self.assertIn("rent-1", {hit["id"] for hit in search(self.db, "出租人收取押金")})
        neighbors = graph(self.db, "rent-1")["citations"]
        self.assertEqual([row["related_id"] for row in neighbors], ["contract-1", "contract-2"])
        self.assertIn("合同法第一条、第二条", neighbors[1]["evidence"])
        self.assertEqual(search(self.db, "住房租赁条例第一条", expand_graph=True)[1]["match"], "citation")

    def test_knowledge_graph_build_and_traversal(self):
        output = self.database.with_name("knowledge.sqlite3")
        report = build_graph(self.database, output)
        self.assertEqual(report["edges"], {"contains": 4, "classified_as": 2, "mentions": 2, "cites": 2})
        self.assertEqual(build_graph(self.database, output), report)
        with closing(open_graph(output)) as db:
            self.assertEqual(db.execute("PRAGMA foreign_key_check").fetchall(), [])
            first = neighborhood(db, "concept:押金", "mentions", limit=1)
            second = neighborhood(db, "concept:押金", "mentions", limit=1, offset=1)
            self.assertTrue(first["has_more"])
            self.assertFalse(second["has_more"])
            self.assertEqual(first["edges"][0]["evidence"], "当事人应当依约返还押金。")
            self.assertTrue(first["edges"][0]["neighbor_url"].endswith("/laws/contract.json"))
            article_id = second["edges"][0]["source"]
            self.assertEqual(article_id, "article:rent-1")
            outgoing = neighborhood(db, article_id, "cites")["edges"]
            self.assertEqual([edge["target"] for edge in outgoing], ["article:contract-1", "article:contract-2"])
            self.assertIn("合同法第一条", outgoing[0]["evidence"])
            owner = neighborhood(db, article_id, "contains")["edges"][0]["source"]
            self.assertEqual(neighborhood(db, owner, "classified_as")["edges"][0]["target"], "category:法律")
            with self.assertRaises(ValueError):
                neighborhood(db, "article:pending-1")

    def test_graph_build_protects_existing_files(self):
        with self.assertRaises(ValueError):
            build_graph(self.database, self.database)
        self.assertEqual(stats(self.db)["articles"], 4)
        other = self.database.with_name("notes.txt")
        other.write_text("保留", encoding="utf-8")
        with self.assertRaises((ValueError, sqlite3.DatabaseError)):
            build_graph(self.database, other)
        self.assertEqual(other.read_text(encoding="utf-8"), "保留")

    def test_ollama_round_trip(self):
        requests = []

        class Stub(BaseHTTPRequestHandler):
            def do_POST(self):
                requests.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
                content = {"insufficient": False, "sections": [{"text": "测试结论", "citations": [1]}]}
                body = json.dumps({"message": {"content": json.dumps(content)}}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        with ThreadingHTTPServer(("127.0.0.1", 0), Stub) as server:
            worker = Thread(target=server.serve_forever, daemon=True)
            worker.start()
            try:
                url = f"http://127.0.0.1:{server.server_port}"
                known = ask(self.db, "出租人收取押金", "qwen2.5:3b", url, timeout=5, ranker="tfidf")
                unknown = ask(self.db, "《虚构法》第一条", "qwen2.5:3b", url, timeout=5)
            finally:
                server.shutdown()
                worker.join()

        self.assertEqual(len(requests), 1)
        self.assertEqual(requests[0][0], "/api/chat")
        self.assertEqual(requests[0][1]["model"], "qwen2.5:3b")
        self.assertEqual(known["sources"][0]["id"], "rent-1")
        self.assertGreaterEqual(known["sources"][0]["rank"], -1.0)
        self.assertLess(known["sources"][0]["rank"], 0.0)
        self.assertTrue(unknown["insufficient"])
        with self.assertRaises(ModelError):
            validated_sections({"insufficient": False, "sections": [{"text": "测试", "citations": [2]}]}, 1)
