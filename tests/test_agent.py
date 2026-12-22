import unittest
from unittest.mock import Mock, patch

from ai.agent import AgentEngine
from ai.web_search import _ResultParser, WebSearchAgent


class TestAgentEngine(unittest.TestCase):
    def setUp(self):
        self.searcher = Mock()
        self.agent = AgentEngine(web_searcher=self.searcher)

    def test_calculator(self):
        self.assertEqual(self.agent.run("calculate 12 * (3 + 2)"), "The answer is 60.")

    def test_calculator_accepts_unicode_multiplication_and_division(self):
        self.assertEqual(self.agent.run("What is 25 × 4?"), "The answer is 100.")
        self.assertEqual(self.agent.run("What is 25 ÷ 5?"), "The answer is 5.")

    def test_calculator_rejects_code(self):
        self.assertIsNone(self.agent.run("calculate __import__('os').system('echo hi')"))

    def test_planner(self):
        answer = self.agent.run("make a plan for learning Python")
        self.assertIn("1. Define the goal", answer)
        self.assertIn("learning Python", answer)

    def test_search_routes_query_to_searcher(self):
        self.searcher.search.return_value = "Web search results"
        self.assertEqual(self.agent.run("search for latest space news"), "Web search results")
        self.searcher.search.assert_called_once_with("latest space news")

    def test_research_routes_natural_language_to_searcher(self):
        self.searcher.search.return_value = "Research results"
        self.assertEqual(self.agent.run("research black holes"), "Research results")
        self.searcher.search.assert_called_once_with("black holes")

    def test_find_information_routes_to_searcher(self):
        self.searcher.search.return_value = "Research results"
        self.assertEqual(self.agent.run("find information about photosynthesis"), "Research results")
        self.searcher.search.assert_called_once_with("photosynthesis")

    def test_explain_routes_to_plain_language_searcher(self):
        self.searcher.explain.return_value = "Simple explanation"
        self.assertEqual(
            self.agent.run("Explain the latest OpenAI news in simple words."),
            "Simple explanation",
        )
        self.searcher.explain.assert_called_once_with(
            "the latest OpenAI news in simple words"
        )

    def test_general_explanation_does_not_trigger_web_search(self):
        self.assertIsNone(self.agent.run("Explain artificial intelligence"))
        self.searcher.explain.assert_not_called()

    def test_search_parser_extracts_result(self):
        html = (
            '<a class="result__a" href="https://example.com/story">Example Story</a>'
            '<a class="result__snippet">A short summary.</a>'
        )
        parser = _ResultParser()
        parser.feed(html)
        self.assertEqual(parser.results[0]["title"], "Example Story")
        self.assertEqual(parser.results[0]["url"], "https://example.com/story")

    def test_bing_rss_parser_extracts_result(self):
        agent = WebSearchAgent()
        rss = b'<rss><channel><item><title>Space story</title><link>https://example.com</link><description>Summary</description></item></channel></rss>'
        with patch.object(agent, "_request", return_value=rss):
            results = agent._search_bing_news("space", 5)
        self.assertEqual(results[0]["title"], "Space story")
        self.assertEqual(results[0]["url"], "https://example.com")

    def test_search_falls_back_to_bing(self):
        agent = WebSearchAgent()
        with patch.object(agent, "_search_duckduckgo", side_effect=OSError("blocked")), \
             patch.object(agent, "_search_bing_news", return_value=[{
                 "title": "Space update", "snippet": "Summary",
                 "url": "https://example.com"
             }]), patch.object(agent, "_read_article", return_value=""):
            answer = agent.search("latest space news")
        self.assertIn("Search source: Bing News", answer)
        self.assertIn("Space update", answer)

    def test_search_includes_ai_summary(self):
        agent = WebSearchAgent()
        results = [
            {"title": "Space update", "snippet": "NASA announced a new space mission. More details follow.", "url": "https://example.com/1"},
            {"title": "Second update", "snippet": "A telescope found a distant planet.", "url": "https://example.com/2"},
        ]
        with patch.object(agent, "_search_duckduckgo", return_value=results), \
             patch.object(agent, "_read_article", return_value=""):
            answer = agent.search("space news")
        self.assertIn("AI Summary:", answer)
        self.assertIn("NASA announced a new space mission.", answer)
        self.assertIn("A telescope found a distant planet.", answer)


    def test_explain_uses_readable_article_text(self):
        agent = WebSearchAgent()
        results = [{
            "title": "AI research update",
            "snippet": "Short headline snippet.",
            "url": "https://example.com/article",
        }]
        article = (
            "Researchers announced a new artificial intelligence system today. "
            "The system helps scientists analyse large amounts of information "
            "more quickly and carefully. The team said further testing is needed."
        )
        with patch.object(agent, "_get_search_results", return_value=("Bing News", results)), \
             patch.object(agent, "_read_article", return_value=article):
            answer = agent.explain("artificial intelligence research")
        self.assertIn("Researchers announced a new artificial intelligence system", answer)
        self.assertIn("readable article paragraphs", answer)
        self.assertNotIn("Short headline snippet.", answer)

    def test_google_news_result_resolves_to_publisher_url(self):
        agent = WebSearchAgent()
        result = {
            "title": "A useful AI story",
            "url": "https://news.google.com/rss/articles/example",
        }
        publisher_results = [{
            "title": "A useful AI story",
            "url": "https://publisher.example/story",
            "snippet": "Publisher summary",
        }]
        with patch.object(agent, "_search_duckduckgo", return_value=publisher_results):
            self.assertEqual(
                agent._resolve_google_news_article_url(result),
                "https://publisher.example/story",
            )

    def test_non_google_news_url_is_not_researched(self):
        agent = WebSearchAgent()
        result = {"title": "A useful story", "url": "https://publisher.example/story"}
        with patch.object(agent, "_search_duckduckgo") as search:
            self.assertEqual(
                agent._resolve_google_news_article_url(result),
                "https://publisher.example/story",
            )
        search.assert_not_called()

    def test_explain_falls_back_to_snippets_when_article_unavailable(self):
        agent = WebSearchAgent()
        results = [{
            "title": "AI research update",
            "snippet": "Researchers announced a new AI research project.",
            "url": "https://example.com/article",
        }]
        with patch.object(agent, "_get_search_results", return_value=("Google News", results)), \
             patch.object(agent, "_read_article", return_value=""):
            answer = agent.explain("AI research")
        self.assertIn("snippets only", answer)
        self.assertIn("Researchers announced a new AI research project.", answer)

    def test_article_container_markup_fallback(self):
        from ai.web_search import _ArticleContainerParser
        document = (
            '<div class="story-body">'
            + ("Publisher story content in nested containers. " * 8)
            + '</div>'
        )
        parser = _ArticleContainerParser()
        parser.feed(document)
        self.assertGreaterEqual(len(parser.text()), 300)
        self.assertIn("Publisher story content", parser.text())

    def test_article_body_markup_fallback(self):
        document = (
            '<div itemprop="articleBody">'
            + ("Publisher marked article text with useful details. " * 8)
            + '</div>'
        )
        parser = __import__("ai.web_search", fromlist=["_ArticleBodyParser"])._ArticleBodyParser()
        parser.feed(document)
        self.assertGreaterEqual(len(parser.text()), 300)
        self.assertIn("Publisher marked article text", parser.text())

    def test_jsonld_article_body_fallback(self):
        document = (
            '<script type="application/ld+json">'
            '{"@type":"NewsArticle","articleBody":"'
            + ("This is readable article content with enough detail. " * 4)
            + '"}</script>'
        )
        text = WebSearchAgent._jsonld_article_text(document)
        self.assertIn("readable article content", text)
        self.assertGreaterEqual(len(text), 100)

    def test_article_summary_splits_sentences(self):
        article = (
            "A new AI model was announced by researchers today. "
            "The model can help analyse scientific data more efficiently. "
            "Researchers say more evaluation is needed before wide use."
        )
        points = WebSearchAgent._summarize_article_text(article, "AI model")
        self.assertEqual(len(points), 3)
        self.assertIn("A new AI model was announced", points[0])

    def test_unsupported_request_returns_none(self):
        self.assertIsNone(self.agent.run("hello Zora"))


if __name__ == "__main__":
    unittest.main()
