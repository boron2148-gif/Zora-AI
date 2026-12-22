"""Small, read-only web search integration for Zora AI.

Uses DuckDuckGo's public HTML results page; no API key or extra package required.
"""
from html.parser import HTMLParser
from urllib.parse import parse_qs, quote_plus, urlparse
from urllib.request import Request, urlopen


class _ResultParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.results = []
        self._current = None
        self._capture = None
        self._buffer = []

    @staticmethod
    def _classes(attrs):
        return set(dict(attrs).get("class", "").split())

    def handle_starttag(self, tag, attrs):
        classes = self._classes(attrs)
        attrs_dict = dict(attrs)
        if tag == "a" and "result__a" in classes:
            self._current = {
                "title": "",
                "url": self._clean_url(attrs_dict.get("href", "")),
                "snippet": "",
            }
            self._capture = "title"
            self._buffer = []
        elif self._current is not None and "result__snippet" in classes:
            self._capture = "snippet"
            self._buffer = []

    def handle_data(self, data):
        if self._capture:
            self._buffer.append(data)

    def handle_endtag(self, tag):
        if self._capture and tag in ("a", "td", "div", "span"):
            value = " ".join(" ".join(self._buffer).split())
            if value:
                self._current[self._capture] = value
            self._capture = None
            self._buffer = []
        if tag == "a" and self._current is not None:
            if self._current["title"] and self._current["url"]:
                self.results.append(self._current)
            self._current = None
            self._capture = None
            self._buffer = []

    @staticmethod
    def _clean_url(raw_url):
        if not raw_url:
            return ""
        if raw_url.startswith("//"):
            raw_url = "https:" + raw_url
        parsed = urlparse(raw_url)
        if parsed.netloc.endswith("duckduckgo.com") and parsed.path == "/l/":
            target = parse_qs(parsed.query).get("uddg", [""])[0]
            parsed = urlparse(target)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            return ""
        return parsed.geturl()


class WebSearchAgent:
    """Fetch a few public search results with a fixed provider and timeout."""

    ENDPOINT = "https://html.duckduckgo.com/html/"

    def search(self, query, limit=5):
        query = " ".join(str(query).split()).strip()
        if not query:
            return "Please tell me what to search for."
        if len(query) > 200:
            query = query[:200]

        request = Request(
            self.ENDPOINT + "?q=" + quote_plus(query),
            headers={"User-Agent": "Mozilla/5.0 (compatible; ZoraAI/1.0)"},
        )
        try:
            with urlopen(request, timeout=8) as response:
                html = response.read(1_000_000).decode("utf-8", errors="replace")
            parser = _ResultParser()
            parser.feed(html)
            results = parser.results[:max(1, min(int(limit), 5))]
        except Exception:
            return (
                "I couldn't reach the web search service right now. "
                "Please try again later."
            )

        if not results:
            return "I couldn't find web results for that search."

        lines = ["Web search results for: " + query]
        for index, result in enumerate(results, 1):
            lines.append(str(index) + ". " + result["title"])
            if result["snippet"]:
                lines.append("   " + result["snippet"])
            lines.append("   " + result["url"])
        lines.append("These are search snippets; open the links to verify details.")
        return "\n".join(lines)
