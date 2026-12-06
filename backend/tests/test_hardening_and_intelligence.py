import unittest
from unittest.mock import patch

from backend.core import config
from backend.core import cognitive_adapter
from backend.tools.code_tools import execute_python
from backend.tools.tool_responder import handle_tool_request_structured


class SecurityHardeningTests(unittest.TestCase):
    def test_code_execution_is_disabled(self):
        self.assertFalse(config.ALLOW_CODE_EXECUTION)
        result = execute_python("print('must not run')")
        self.assertNotEqual(result["returncode"], 0)
        self.assertIn("disabled", result["stderr"].lower())

    def test_structured_execute_tool_fails_closed(self):
        result = handle_tool_request_structured(
            "execute", {"code": "print('must not run')"}, allow_execute=True
        )
        self.assertNotEqual(result["returncode"], 0)
        self.assertIn("disabled", result["stderr"].lower())


class IntelligenceRoutingTests(unittest.TestCase):
    def test_non_academic_search_returns_search_answer(self):
        sources = [{"title": "Kenya business finance", "snippet": "Sources of business finance"}]
        with patch.object(cognitive_adapter, "detect_tone", return_value="neutral"), \
             patch.object(cognitive_adapter, "_force_academic", return_value=False), \
             patch.object(cognitive_adapter, "is_knowledge_query", return_value=False), \
             patch.object(cognitive_adapter, "route_intent", return_value={"intent": "knowledge", "search_needed": True}), \
             patch.object(cognitive_adapter, "build_plan", return_value=[]), \
             patch.object(cognitive_adapter, "run_tools", return_value=([], sources, [])), \
             patch.object(cognitive_adapter, "extract_entities", return_value=[]), \
             patch.object(cognitive_adapter, "_source_relevance", return_value=0.9), \
             patch.object(cognitive_adapter, "generate_search_answer", return_value="Grounded answer") as generate:
            answer, metadata = cognitive_adapter.cognitive_process(
                user_input="Explain sources of business finance",
                user_id="test-session",
                tone="default",
                memory=None,
                vector_store=None,
                search_index=None,
                profile_context="",
                fallback_fn=lambda prompt: "fallback",
                academic_template="summary",
                citation_style="APA",
                strict_sources=False,
                academic_instructions="",
            )
        self.assertEqual(answer, "Grounded answer")
        self.assertIn("relevance", metadata)
        generate.assert_called_once()


if __name__ == "__main__":
    unittest.main()
