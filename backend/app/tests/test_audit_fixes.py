"""Regression tests for security, correctness, and lifecycle fixes from the codebase audit."""

import io
import json
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi import UploadFile
from openai import APITimeoutError
from pypdf import PdfReader
from starlette.testclient import TestClient

from app import config, llm, memory_store
from app.main import app
from app.pdf_generator import generate_pdf_report
from app.pdf_handler import ExtractedPDF, PDFPage, read_and_validate_pdf_upload
from app.source_collector import ExtractedSource, SourceCollection, SourceMetadata, SourceType
from app.summarization_jobs import JobConfig, JobManager, JobStatus, SummaryStyle, get_job_manager, is_valid_job_id
from app.synthesis import extract_citations


def _minimal_pdf_bytes(text: str = "Audit test PDF content") -> bytes:
    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas

    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    c.drawString(100, 750, text)
    c.showPage()
    c.save()
    return buf.getvalue()


class AuditSecurityAndBugFixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def setUp(self):
        self._orig_token = config.API_AUTH_TOKEN
        self._orig_provider = config.LLM_PROVIDER
        self._orig_xai = config.XAI_API_KEY
        self._orig_openai = config.OPENAI_API_KEY
        self._orig_gemini = config.GEMINI_API_KEY
        self._orig_anthropic = config.ANTHROPIC_API_KEY
        self._orig_ollama = config.OLLAMA_BASE_URL
        self._orig_backend_dir = config.BACKEND_DIR
        self._temp_dir = tempfile.TemporaryDirectory()
        config.BACKEND_DIR = Path(self._temp_dir.name)
        config.API_AUTH_TOKEN = ""
        config.LLM_PROVIDER = "none"

    def tearDown(self):
        config.API_AUTH_TOKEN = self._orig_token
        config.LLM_PROVIDER = self._orig_provider
        config.XAI_API_KEY = self._orig_xai
        config.OPENAI_API_KEY = self._orig_openai
        config.GEMINI_API_KEY = self._orig_gemini
        config.ANTHROPIC_API_KEY = self._orig_anthropic
        config.OLLAMA_BASE_URL = self._orig_ollama
        config.BACKEND_DIR = self._orig_backend_dir
        self._temp_dir.cleanup()
        llm.reset_clients()

    # 1. Job ID path traversal rejection
    def test_job_id_path_traversal_rejected(self):
        manager = JobManager()
        self.assertFalse(is_valid_job_id("..\\..\\secret"))
        self.assertFalse(is_valid_job_id("../etc/passwd"))
        self.assertFalse(is_valid_job_id("dummy_job"))
        self.assertTrue(is_valid_job_id(str(uuid.uuid4())))

        # Traversal attempts must return 404 (never 200 or 500) and never read/delete outside jobs dir
        for bad_id in ("..\\..\\secret", "not-a-uuid", "..%5C..%5Csecret"):
            res_status = self.client.get(f"/jobs/{bad_id}/status")
            self.assertIn(res_status.status_code, (404,))
            res_pdf = self.client.get(f"/jobs/{bad_id}/pdf")
            self.assertIn(res_pdf.status_code, (404,))
            manager.delete_job(bad_id)

    # 2. .env newline injection & transactional non-mutation
    def test_env_newline_injection_rejected_and_transactional(self):
        config.save_provider_config("grok", api_key="xai-clean-key-1234", set_active=True)

        with self.assertRaises(ValueError):
            config.save_provider_config("grok", api_key="xai-bad\nAPI_AUTH_TOKEN=", set_active=True)
        with self.assertRaises(ValueError):
            config.save_provider_config("openai", model="gpt-4o\r\nALLOW_CUSTOM_PROVIDER_URLS=true", set_active=True)

        # Original active provider must remain untouched
        self.assertEqual(config.LLM_PROVIDER, "grok")
        self.assertEqual(config.XAI_API_KEY, "xai-clean-key-1234")

        # HTTP endpoints must return 400 (not 500) on ValueError
        res_cfg = self.client.post(
            "/provider/configure",
            json={"provider": "grok", "api_key": "xai-key\nINJECTED=1", "test_first": False},
        )
        self.assertEqual(res_cfg.status_code, 400)

        res_url = self.client.post(
            "/provider/configure",
            json={"provider": "grok", "api_key": "xai-key", "base_url": "https://evil.example.com", "test_first": False},
        )
        self.assertEqual(res_url.status_code, 400)
        self.assertEqual(config.XAI_BASE_URL, "https://api.x.ai/v1")

        res_act = self.client.post("/activate", json={"api_key": "xai-key\nBAD=1", "provider": "grok"})
        self.assertEqual(res_act.status_code, 400)

    # 3. /ask works for all providers (openai, anthropic, ollama, grok, gemini, none)
    def test_generate_answer_works_for_all_providers(self):
        memories = [
            {
                "id": "m1:0",
                "document_id": "m1",
                "text": "MemoryMind stores browser memories locally.",
                "source_title": "MemoryMind Docs",
                "source_url": "https://example.com/docs",
                "score": 0.9,
            }
        ]
        provider_patches = [
            ("openai", "OPENAI_API_KEY", "sk-test-123", "_complete_openai"),
            ("anthropic", "ANTHROPIC_API_KEY", "sk-ant-123", "_complete_anthropic"),
            ("ollama", "OLLAMA_BASE_URL", "http://localhost:11434", "_complete_ollama"),
            ("grok", "XAI_API_KEY", "xai-test-123", "_complete_grok"),
            ("gemini", "GEMINI_API_KEY", "AIza-test-123", "_complete_gemini"),
        ]
        for prov, attr, val, fn_name in provider_patches:
            with self.subTest(provider=prov):
                config.LLM_PROVIDER = prov
                setattr(config, attr, val)
                with patch.object(llm, fn_name, return_value="MemoryMind stores memories locally [1]."):
                    ans, cited = llm.generate_answer_with_citations("Where are memories stored?", memories)
                self.assertIn("MemoryMind", ans)
                self.assertEqual(cited, [1])

        config.LLM_PROVIDER = "none"
        ans_none, cited_none = llm.generate_answer_with_citations("Where are memories stored?", memories)
        self.assertIn("MemoryMind", ans_none)
        self.assertEqual(cited_none, [])

    # 4. Origin/Host middleware blocks untrusted Host and cross-site Origin
    def test_origin_and_host_middleware_blocks_untrusted_requests(self):
        res_bad_host = self.client.get("/provider/status", headers={"Host": "evil.attacker.com"})
        self.assertEqual(res_bad_host.status_code, 403)

        minimal_pdf = _minimal_pdf_bytes("CSRF test")
        res_bad_origin = self.client.post(
            "/memory/pdf",
            headers={"Origin": "https://evil-site.example"},
            files={"file": ("test.pdf", minimal_pdf, "application/pdf")},
        )
        self.assertEqual(res_bad_origin.status_code, 403)

        res_bad_job_origin = self.client.post(
            "/jobs/create",
            headers={"Origin": "https://evil-site.example"},
            json={"urls": ["https://example.com"]},
        )
        self.assertEqual(res_bad_job_origin.status_code, 403)

        # Valid localhost origin is permitted
        res_good_origin = self.client.get(
            "/provider/status",
            headers={"Origin": "http://localhost:3000"},
        )
        self.assertEqual(res_good_origin.status_code, 200)

    # 5. SourceType.UPLOADED_PDF citation schema & PDF report generation
    def test_uploaded_pdf_citation_schema_and_synthesis_citations(self):
        manager = JobManager()
        collection = SourceCollection()
        pdf_bytes = _minimal_pdf_bytes("Quantum computing uses qubits.")
        from app.pdf_handler import extract_pdf

        extracted = extract_pdf(pdf_bytes, "quantum.pdf")
        collection.add_pdf(pdf_bytes, "quantum.pdf", extracted)

        sources = collection.get_all_sources()
        self.assertEqual(sources[0].metadata.source_type, SourceType.UPLOADED_PDF)

        cits = manager._extract_citations("Claim [Source: quantum.pdf:page 1].", sources)
        self.assertEqual(len(cits), 1)
        self.assertEqual(cits[0]["type"], "pdf")
        self.assertEqual(cits[0]["filename"], "quantum.pdf")
        self.assertEqual(cits[0]["page"], 1)

        # synthesis.extract_citations must include type="pdf" and render in References
        synth_cits = extract_citations("Claim [Source: quantum.pdf:page 1].", [extracted])
        self.assertEqual(synth_cits[0]["type"], "pdf")
        report_bytes = generate_pdf_report(
            "# Summary\nClaim [Source: quantum.pdf:page 1].",
            [extracted],
            synth_cits,
            "Report",
            sources,
        )
        reader = PdfReader(io.BytesIO(report_bytes))
        full_pdf_text = "\n".join(page.extract_text() or "" for page in reader.pages)
        self.assertIn("References", full_pdf_text)
        self.assertIn("quantum.pdf", full_pdf_text)
        self.assertIn("Extraction Details", full_pdf_text)

    # 6. ReportLab XML escaping for &, <, > in titles, headings, sources, URLs
    def test_pdf_generator_escapes_xml_characters(self):
        citations = [
            {
                "type": "webpage",
                "title": "R&D <Overview> & Benchmarks",
                "url": "https://example.com/search?a=1&b=2&tag=<test>",
            }
        ]
        synthesis = "# R&D <Findings> & Notes\n\n- Metric A < B & C > D [Source: R&D <Overview> & Benchmarks]\n"
        pdf_bytes = generate_pdf_report(
            synthesis,
            [],
            citations,
            title="R&D <2026> & Beyond",
        )
        self.assertTrue(pdf_bytes.startswith(b"%PDF"))
        self.assertGreater(len(pdf_bytes), 500)

    # 7. Local file:// PDF upload succeeds (200) and javascript: URL returns 422
    def test_memory_pdf_handles_file_url_and_rejects_javascript_url(self):
        pdf_bytes = _minimal_pdf_bytes("Local PDF knowledge content.")
        res_local = self.client.post(
            "/memory/pdf",
            files={"file": ("local_doc.pdf", pdf_bytes, "application/pdf")},
            data={"source_url": "file:///C:/Users/Test/local_doc.pdf", "source_title": "Local Doc"},
        )
        self.assertEqual(res_local.status_code, 200, res_local.text)
        self.assertTrue(res_local.json()["success"])
        self.assertEqual(res_local.json()["url"], "")

        res_bad = self.client.post(
            "/memory/pdf",
            files={"file": ("bad_doc.pdf", pdf_bytes, "application/pdf")},
            data={"source_url": "javascript:alert(1)", "source_title": "Bad"},
        )
        self.assertEqual(res_bad.status_code, 422)

    # 8. Non-ASCII filename Content-Disposition header encoding
    def test_non_ascii_pdf_download_header_succeeds(self):
        manager = get_job_manager()
        collection = SourceCollection()
        collection.add_webpage(url="https://example.com", title="Café — Résumé 日本語", text="Some content")
        job = manager.create_job(collection, JobConfig(summary_style=SummaryStyle.DETAILED))
        try:
            job.pdf_bytes = _minimal_pdf_bytes("Unicode title test")
            job.progress.stage = JobStatus.COMPLETED

            res = self.client.get(f"/jobs/{job.job_id}/pdf")
            self.assertEqual(res.status_code, 200)
            disp = res.headers.get("content-disposition", "")
            self.assertIn("filename*=UTF-8''", disp)
        finally:
            manager.delete_job(job.job_id)

    # 9. Synthesis fallback executes when retries exhaust + Anthropic/Ollama support
    def test_synthesis_fallback_executes_after_retries_and_supports_anthropic(self):
        manager = JobManager()
        mock_grok = MagicMock()
        mock_grok.chat.completions.create.side_effect = APITimeoutError(request=MagicMock())

        config.SYNTHESIS_FALLBACK_ENABLED = True
        config.OPENAI_API_KEY = "sk-fallback-key"
        with patch("app.llm._get_grok_synthesis_client", return_value=mock_grok), \
             patch.object(manager, "_synthesize_with_openai", return_value="OpenAI fallback synthesis") as mock_oai:
            result = manager._synthesize_with_grok("sys", "usr", 500)
        self.assertEqual(result, "OpenAI fallback synthesis")
        mock_oai.assert_called_once()

        config.LLM_PROVIDER = "anthropic"
        config.ANTHROPIC_API_KEY = "sk-ant-test"
        collection = SourceCollection()
        collection.add_webpage(url="https://example.com", title="Test", text="Sample content")
        job = manager.create_job(collection, JobConfig())
        with patch.object(manager, "_synthesize_with_anthropic", return_value="Anthropic synthesis"):
            import asyncio
            text, _ = asyncio.run(manager._synthesize_sources(job))
        self.assertEqual(text, "Anthropic synthesis")

    # 11. Persisted job reload preserves original report filename
    def test_persisted_job_reload_preserves_filename(self):
        manager = JobManager()
        collection = SourceCollection()
        collection.add_webpage(url="https://example.com", title="Quantum Optics Paper", text="Photons and lasers.")
        job = manager.create_job(collection, JobConfig(summary_style=SummaryStyle.NOTES))
        expected_name = job.get_report_filename()
        job.progress.stage = JobStatus.COMPLETED
        manager._persist_job(job)

        # Simulate server restart by clearing in-memory jobs dict
        manager.jobs.clear()
        reloaded = manager.get_job(job.job_id)
        self.assertIsNotNone(reloaded)
        self.assertEqual(reloaded.get_report_filename(), expected_name)

    # 12. _parse_dynamic_tags returns tags even when topics=[]
    def test_parse_dynamic_tags_with_empty_topics(self):
        meta = {
            "topics": "[]",
            "tags": json.dumps([{"label": "Vector DB", "score": 1.0}]),
        }
        tags = memory_store._parse_dynamic_tags(meta)
        self.assertEqual(len(tags), 1)
        self.assertEqual(tags[0]["label"], "Vector DB")


class SmallChunkPDFUploadTests(unittest.IsolatedAsyncioTestCase):
    # 10. Small-chunk streaming PDF upload validation (2-byte first chunk succeeds)
    async def test_small_initial_chunks_valid_pdf_succeeds(self):
        pdf_payload = _minimal_pdf_bytes("Small chunk test")

        class TwoByteChunkUpload(UploadFile):
            def __init__(self):
                super().__init__(file=io.BytesIO(), filename="tiny_chunks.pdf")
                self.offset = 0

            async def read(self, size: int = -1) -> bytes:
                if self.offset >= len(pdf_payload):
                    return b""
                step = 2 if self.offset < 10 else 65536
                chunk = pdf_payload[self.offset : self.offset + step]
                self.offset += len(chunk)
                return chunk

        data = await read_and_validate_pdf_upload(TwoByteChunkUpload())
        self.assertEqual(data, pdf_payload)


if __name__ == "__main__":
    unittest.main()
