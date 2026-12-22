"""Small, read-only web search integration for Zora AI.

Tries DuckDuckGo HTML first, then Bing News RSS as a fallback.
Uses only the Python standard library; no API key is required.
"""
from html.parser import HTMLParser
from urllib.error import URLError, HTTPError
from urllib.parse import parse_qs, quote_plus, urlparse
from urllib.request import Request, urlopen, build_opener, HTTPRedirectHandler
import ipaddress
import socket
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


class _ArticleParser(HTMLParser):
    """Extract readable title and paragraph text from an HTML article."""

    BLOCKED = {"script", "style", "noscript", "nav", "footer", "header", "aside"}

    def __init__(self):
        super().__init__()
        self.paragraphs = []
        self._blocked = 0
        self._capture = False
        self._buffer = []

    def handle_starttag(self, tag, attrs):
        if tag in self.BLOCKED:
            self._blocked += 1
        elif not self._blocked and tag == "p":
            self._capture = True
            self._buffer = []

    def handle_data(self, data):
        if not self._blocked and self._capture:
            self._buffer.append(data)

    def handle_endtag(self, tag):
        if tag in self.BLOCKED and self._blocked:
            self._blocked -= 1
        elif tag == "p" and self._capture:
            paragraph = " ".join(" ".join(self._buffer).split())
            if len(paragraph) >= 60:
                self.paragraphs.append(paragraph)
            self._capture = False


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
    def _is_public_article_url(url):
        """Allow only HTTP(S) hosts that resolve to public IP addresses."""
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            return False
        if parsed.hostname.casefold() in {"localhost", "localhost.localdomain"}:
            return False
        try:
            addresses = {
                item[4][0]
                for item in socket.getaddrinfo(
                    parsed.hostname, None, type=socket.SOCK_STREAM
                )
            }
            return bool(addresses) and all(
                ipaddress.ip_address(address).is_global for address in addresses
            )
        except (OSError, ValueError):
            return False

    def _read_article(self, url):
        """Fetch a small public HTML page without following redirects."""
        if not self._is_public_article_url(url):
            return ""
        class _NoRedirect(HTTPRedirectHandler):
            def redirect_request(self, req, fp, code, msg, headers, newurl):
                return None

        request = Request(
            url,
            headers={
                "User-Agent": "Mozilla/5.0 (compatible; ZoraAI/1.0)",
                "Accept": "text/html",
            },
        )
        try:
            with build_opener(_NoRedirect).open(request, timeout=6) as response:
                if "text/html" not in response.headers.get("Content-Type", "").lower():
                    return ""
                raw = response.read(500_000)
            parser = _ArticleParser()
            parser.feed(raw.decode("utf-8", errors="replace"))
            return " ".join(parser.paragraphs)[:6000]
        except (URLError, HTTPError, TimeoutError, OSError, ValueError):
            return ""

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
        """Explain search findings using snippets and any readable article text."""
        results_text = self.search(query, limit=limit)
        if not results_text.startswith("Web search results for:"):
            return results_text

        summary_lines = []
        article_lines = []
        in_summary = False
        in_articles = False
        for line in results_text.splitlines():
            if line.startswith("AI Summary:"):
                in_summary = True
                continue
            if line.startswith("Readable article text:"):
                in_summary = False
                in_articles = True
                continue
            if in_summary and line.startswith("- "):
                summary_lines.append(line[2:].strip())
            elif in_summary and line and not line.startswith("- "):
                in_summary = False
            if in_articles and line.strip() and not line.startswith("Check publisher"):
                if line.startswith("- "):
                    continue
                article_lines.append(line.strip())

        if not summary_lines and not article_lines:
            return (
                "I found search results, but not enough readable information "
                "to explain them. Please open a result or try another search."
            )

        explanation = "Simple explanation of " + str(query).strip() + ":\\n"
        if article_lines:
            explanation += "What the articles say (short extracts):\\n"
            explanation += "\\n".join("- " + item[:500] for item in article_lines[:2])
        else:
            explanation += "\\n".join("- " + item for item in summary_lines)
            explanation += (
                "\\n\\nNote: This is based on search-result snippets, "
                "not full article text."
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
                    article_count = 0
                    for result in results[:2]:
                        article_text = self._read_article(result.get("url", ""))
                        if article_text:
                            if article_count == 0:
                                lines.append("Readable article text:")
                            lines.append("- " + result["title"])
                            lines.append("  " + article_text[:900])
                            article_count += 1
                    if not article_count:
                        lines.append(
                            "Full article text was unavailable; showing search snippets only."
                        )
                    lines.append(
                        "Check publisher links for complete details and updates."
                    )
                    return "\n".join(lines)
                errors.append(provider + " returned no results")
            except (URLError, HTTPError, TimeoutError, OSError, ValueError, ET.ParseError) as error:
                errors.append(provider + " request failed")

        return (
            "I couldn't reach either web search source right now. "
            "Please try again later."
        )
