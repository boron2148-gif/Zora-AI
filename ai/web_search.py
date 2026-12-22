"""Small, read-only web search integration for Zora AI.

Tries DuckDuckGo HTML first, then Bing News RSS as a fallback.
Uses only the Python standard library; no API key is required.
"""
from html.parser import HTMLParser
from urllib.error import URLError, HTTPError
from urllib.parse import parse_qs, quote_plus, urlparse
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET
import html
import re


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
    """Fetch a few public search results with bounded timeouts."""

    DDG_ENDPOINT = "https://html.duckduckgo.com/html/"
    BING_ENDPOINT = "https://www.bing.com/news/search"

    @staticmethod
    def _request(url):
        request = Request(
            url,
            headers={"User-Agent": "Mozilla/5.0 (compatible; ZoraAI/1.0)"},
        )
        with urlopen(request, timeout=8) as response:
            return response.read(1_000_000)

    def _search_duckduckgo(self, query, limit):
        url = self.DDG_ENDPOINT + "?q=" + quote_plus(query)
        html = self._request(url).decode("utf-8", errors="replace")
        parser = _ResultParser()
        parser.feed(html)
        return parser.results[:limit]

    def _search_bing_news(self, query, limit):
        url = self.BING_ENDPOINT + "?q=" + quote_plus(query) + "&format=rss"
        raw = self._request(url)
        root = ET.fromstring(raw)
        results = []
        for item in root.findall(".//item"):
            title = (item.findtext("title") or "").strip()
            link = (item.findtext("link") or "").strip()
            description = (item.findtext("description") or "").strip()
            parsed = urlparse(link)
            if title and parsed.scheme in ("http", "https") and parsed.netloc:
                results.append({
                    "title": title,
                    "url": link,
                    "snippet": description,
                })
            if len(results) >= limit:
                break
        return results

    def _search_google_news(self, query, limit):
        """Use Google News RSS as an additional no-key fallback."""
        url = (
            "https://news.google.com/rss/search?q="
            + quote_plus(query)
            + "&hl=en-IN&gl=IN&ceid=IN:en"
        )
        raw = self._request(url)
        root = ET.fromstring(raw)
        results = []
        for item in root.findall(".//item"):
            title = (item.findtext("title") or "").strip()
            link = (item.findtext("link") or "").strip()
            description = (item.findtext("description") or "").strip()
            parsed = urlparse(link)
            if title and parsed.scheme in ("http", "https") and parsed.netloc:
                results.append({
                    "title": title,
                    "url": link,
                    "snippet": description,
                })
            if len(results) >= limit:
                break
        return results

    @staticmethod
    def _summarize_results(results, max_points=3):
        """Create a short extractive summary from search-result snippets."""
        points = []
        seen = set()
        for result in results:
            title = html.unescape(result.get("title", "")).strip()
            snippet = html.unescape(result.get("snippet", "")).strip()
            snippet = re.sub(r"<[^>]+>", " ", snippet)
            snippet = " ".join(snippet.split())
            candidate = snippet or title
            if not candidate:
                continue
            parts = re.split(r"(?<=[.!?])\s+", candidate)
            candidate = parts[0].strip()
            if len(candidate) > 240:
                candidate = candidate[:237].rsplit(" ", 1)[0] + "..."
            key = candidate.casefold()
            if key not in seen:
                seen.add(key)
                points.append(candidate)
            if len(points) >= max_points:
                break

        if not points:
            return "AI Summary: Search results found, but there were no readable snippets."
        return "AI Summary:\n" + "\n".join(
            "- " + point for point in points
        )

    def explain(self, query, limit=5):
        """Explain current search findings in plain language using result snippets."""
        results_text = self.search(query, limit=limit)
        if not results_text.startswith("Web search results for:"):
            return results_text

        summary_lines = []
        in_summary = False
        for line in results_text.splitlines():
            if line.startswith("AI Summary:"):
                in_summary = True
                continue
            if in_summary and line.startswith("- "):
                summary_lines.append(line[2:].strip())
            elif in_summary and line and not line.startswith("- "):
                break

        if not summary_lines:
            return (
                "I found search results, but not enough readable information "
                "to explain them. Please open a result or try another search."
            )

        explanation = "Simple explanation of " + str(query).strip() + ":\n"
        explanation += "\n".join("- " + item for item in summary_lines)
        explanation += (
            "\n\nNote: This explanation is based on search-result snippets, "
            "not a full reading of every article."
        )
        return explanation

    def search(self, query, limit=5):
        query = " ".join(str(query).split()).strip()
        if not query:
            return "Please tell me what to search for."
        if len(query) > 200:
            query = query[:200]
        limit = max(1, min(int(limit), 5))

        errors = []
        for provider, search_method in (
            ("DuckDuckGo", self._search_duckduckgo),
            ("Bing News", self._search_bing_news),
            ("Google News", self._search_google_news),
        ):
            try:
                results = search_method(query, limit)
                if results:
                    lines = ["Web search results for: " + query,
                             "Search source: " + provider,
                             self._summarize_results(results)]
                    for index, result in enumerate(results, 1):
                        lines.append(str(index) + ". " + result["title"])
                        if result["snippet"]:
                            lines.append("   " + result["snippet"])
                        lines.append("   " + result["url"])
                    lines.append(
                        "These are search snippets; open the links to verify details."
                    )
                    return "\n".join(lines)
                errors.append(provider + " returned no results")
            except (URLError, HTTPError, TimeoutError, OSError, ValueError, ET.ParseError) as error:
                errors.append(provider + " request failed")

        return (
            "I couldn't reach either web search source right now. "
            "Please try again later."
        )
