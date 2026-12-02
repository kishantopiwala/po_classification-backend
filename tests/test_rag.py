"""Deterministic two-call, failure, ranking and indexing contract checks."""

import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import httpx
from backend.app.core.config import Settings
from backend.app.po.models import POLineItem, PurchaseOrder
from backend.app.po.schemas import SearchFilters
from backend.app.po.service import POService
from backend.app.rag.service import embed, fuse, index_orders, retrieve, run_rag_chat
from sqlalchemy.dialects import postgresql

VECTOR = [1.0] + [0.0] * 1023


class RAGTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.calls = []
        self.settings = Settings(
            database_url="", embedding_model="test-embedding", chat_model="test-chat"
        )
        self.po = SimpleNamespace(settings=self.settings)
        self.factory = httpx.AsyncClient

    def transport(self, bad_vector=False, bad_chat=False):
        def handle(request):
            import json

            body = json.loads(request.content)
            self.calls.append((request.url.path, body))
            if request.url.path == "/api/embed":
                return httpx.Response(
                    200,
                    json={
                        "embeddings": [[0.0]]
                        if bad_vector
                        else [VECTOR for _ in body["input"]]
                    },
                )
            if request.url.path == "/api/chat":
                return httpx.Response(
                    200,
                    json={
                        "done": True,
                        "done_reason": "length" if bad_chat else "stop",
                        "message": {"role": "assistant", "content": "Found PO 000123."},
                    },
                )
            raise AssertionError(f"Unexpected model request: {request.url.path}")

        transport = httpx.MockTransport(handle)
        return lambda **kwargs: self.factory(transport=transport, **kwargs)

    async def test_exactly_one_embed_and_one_generation_no_tools_or_intent(self):
        evidence = {
            "results": [
                {
                    "source_type": "purchase_order",
                    "purchase_order": {"po_number": "000123"},
                    "line_item": None,
                }
            ],
            "complete": False,
        }
        filters = SearchFilters(po_number="000123", limit=5)
        with (
            patch(
                "backend.app.rag.service.httpx.AsyncClient",
                side_effect=self.transport(),
            ),
            patch(
                "backend.app.rag.service.retrieve", new=AsyncMock(return_value=evidence)
            ) as search,
        ):
            answer, results = await run_rag_chat(
                self.po,
                [
                    {"role": "system", "content": "Old tool instructions"},
                    {"role": "user", "content": "Find 000123"},
                ],
                "Find 000123",
                filters,
            )
        self.assertEqual([path for path, _ in self.calls], ["/api/embed", "/api/chat"])
        search.assert_awaited_once_with(self.po, "Find 000123", VECTOR, filters)
        self.assertEqual(answer, "Found PO 000123.")
        self.assertEqual(results[0]["data"], evidence)
        payload = self.calls[1][1]
        self.assertNotIn("tools", payload)
        self.assertNotIn("Old tool instructions", str(payload))
        self.assertIn("000123", payload["messages"][-1]["content"])
        self.assertFalse(self.calls[0][1]["truncate"])

    async def test_large_order_keeps_source_and_marks_partial_evidence(self):
        from backend.app.rag.service import answer_messages

        results = [
            {
                "source_type": "purchase_order",
                "purchase_order": {
                    "po_number": "000123",
                    "source_url": "/documents/example",
                    "line_items": [
                        {"item_number": str(i), "description": "packaging " * 300}
                        for i in range(100)
                    ],
                },
            }
        ]
        prompt = answer_messages(
            [],
            "What packaging is on PO 000123?",
            {"results": results},
            SearchFilters(),
            5000,
        )
        self.assertLessEqual(sum(len(m["content"]) for m in prompt), 5000)
        self.assertIn("/documents/example", prompt[-1]["content"])
        self.assertIn('"evidence_truncated":true', prompt[-1]["content"])
        self.assertEqual(len(results[0]["purchase_order"]["line_items"]), 100)

    async def test_bad_embeddings_stop_before_retrieval_or_generation(self):
        with (
            patch(
                "backend.app.rag.service.httpx.AsyncClient",
                side_effect=self.transport(bad_vector=True),
            ),
            patch("backend.app.rag.service.retrieve", new=AsyncMock()) as search,
        ):
            with self.assertRaises(ValueError):
                await run_rag_chat(self.po, [], "bags", SearchFilters())
            search.assert_not_awaited()
        self.assertEqual(len(self.calls), 1)

    async def test_no_generation_retry_after_truncated_answer(self):
        with (
            patch(
                "backend.app.rag.service.httpx.AsyncClient",
                side_effect=self.transport(bad_chat=True),
            ),
            patch(
                "backend.app.rag.service.retrieve",
                new=AsyncMock(return_value={"results": []}),
            ),
            self.assertRaises(ValueError),
        ):
            await run_rag_chat(self.po, [], "bags", SearchFilters())
        self.assertEqual(len(self.calls), 2)

    async def test_nonfinite_and_zero_vectors_rejected(self):
        for vector in ([float("nan")] * 1024, [0.0] * 1024):

            def handle(request, vector=vector):
                # JSON cannot encode NaN; exercise it in a mocked parsed payload.
                response = unittest.mock.Mock()
                response.raise_for_status.return_value = None
                response.json.return_value = {"embeddings": [vector]}
                return response

            client = AsyncMock()
            client.__aenter__.return_value = client
            client.post.side_effect = lambda *a, **kw: handle(None)
            with (
                patch("backend.app.rag.service.httpx.AsyncClient", return_value=client),
                self.assertRaises(ValueError),
            ):
                await embed(self.settings, ["bags"])

    def test_exact_identifiers_outrank_semantic_and_fusion_is_deterministic(self):
        self.assertEqual(
            fuse(["semantic", "both"], ["both", "keyword"], ["exact"], 3),
            ["exact", "both", "semantic"],
        )

    async def test_indexing_skips_unchanged_content_and_upserts_changes(self):
        import hashlib

        from backend.app.rag.service import sources

        po = PurchaseOrder(id=uuid4(), document_id=uuid4(), po_number="000123")
        po.items = [
            POLineItem(
                id=uuid4(), line_number=1, item_number="0098", description="Apple bags"
            )
        ]
        entries = list(sources(po))
        existing = [
            SimpleNamespace(
                source_key=e["source_key"],
                content_hash=hashlib.sha256(e["content"].encode()).hexdigest(),
                embedding_model=self.settings.embedding_model,
            )
            for e in entries
        ]
        session = AsyncMock()
        session.scalars.return_value = SimpleNamespace(all=lambda: existing)
        with patch(
            "backend.app.rag.service.embed", new=AsyncMock(return_value=[VECTOR])
        ) as embedding:
            self.assertEqual(await index_orders(session, self.settings, [po]), 0)
            embedding.assert_not_awaited()
            po.items[0].description = "Pear bags"
            self.assertEqual(await index_orders(session, self.settings, [po]), 1)
            embedding.assert_awaited_once()
            self.assertIn(
                "ON CONFLICT",
                str(
                    session.execute.call_args.args[0].compile(
                        dialect=postgresql.dialect()
                    )
                ),
            )

    async def test_sql_filters_apply_to_all_candidate_queries(self):
        session = AsyncMock()
        statements = []

        async def scalars(statement):
            statements.append(statement)
            return SimpleNamespace(all=list)

        session.scalars.side_effect = scalars
        session.__aenter__.return_value = session
        database = SimpleNamespace(sessions=lambda: session)
        po = POService(database, self.settings)
        await retrieve(
            po,
            "00123",
            VECTOR,
            SearchFilters(
                item_number="00123",
                date_from="2026-04-01",
                date_before="2026-05-01",
                currency="USD",
            ),
        )
        for statement in statements[:3]:
            sql = str(statement.compile(dialect=postgresql.dialect()))
            self.assertIn("purchase_orders.is_revised IS false", sql)
            self.assertIn("purchase_orders.currency =", sql)
            self.assertIn("purchase_orders.issue_date >=", sql)
            self.assertIn("purchase_orders.issue_date <", sql)
            self.assertIn("po_line_items.item_number =", sql)
            self.assertIn("search_embeddings.embedding_model =", sql)
