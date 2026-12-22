"""Small, read-only web search integration for Zora AI.

Tries DuckDuckGo HTML first, then Bing News RSS as a fallback.
Uses only the Python standard library; no API key is required.
"""
from html.parser import HTMLParser
from urllib.error import URLError, HTTPError
from urllib.parse import parse_qs, quote_plus, urlparse
from urllib.request import Request, urlopen, build_opener, HTTPRedirectHandler
import ipaddress
import json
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


class _ArticleContainerParser(HTMLParser):
    """Extract text from common publisher article containers."""

    BLOCKED = {"script", "style", "noscript", "nav", "footer", "header", "aside", "form"}
    ARTICLE_MARKERS = {
        "article-body", "article-content", "story-body", "post-content",
        "entry-content", "article__content", "story__content",
        "articletext", "article_text", "storytext", "story_text",
    }

    def __init__(self):
        super().__init__()
        self.depth = 0
        self.blocked = 0
        self.parts = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag in self.BLOCKED:
            self.blocked += 1
            return
        if self.blocked:
            return
        markers = set((attrs.get("class", "") + " " + attrs.get("id", "")).casefold().replace("_", "-").split())
        if self.depth:
            self.depth += 1
        elif tag in {"article", "main", "section", "div"} and markers.intersection(self.ARTICLE_MARKERS):
            self.depth = 1

    def handle_endtag(self, tag):
        if tag in self.BLOCKED and self.blocked:
            self.blocked -= 1
        elif self.depth and not self.blocked:
            self.depth -= 1

    def handle_data(self, data):
        if self.depth and not self.blocked and data.strip():
            self.parts.append(data.strip())

    def text(self):
        return " ".join(" ".join(self.parts).split())


class _ArticleBodyParser(HTMLParser):
    """Extract publisher-marked articleBody containers when paragraphs are absent."""

    def __init__(self):
        super().__init__()
        self.depth = 0
        self.parts = []

    def handle_starttag(self, tag, attrs):
        attrs_dict = dict(attrs)
        itemprop = attrs_dict.get("itemprop", "").split()
        if self.depth:
            self.depth += 1
        elif "articleBody" in itemprop:
            self.depth = 1

    def handle_endtag(self, tag):
        if self.depth:
            self.depth -= 1

    def handle_data(self, data):
        if self.depth and data.strip():
            self.parts.append(data.strip())

    def text(self):
        return " ".join(" ".join(self.parts).split())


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

    @staticmethod
    def _jsonld_article_text(document):
        """Read articleBody fields embedded in common JSON-LD metadata."""
        bodies = []
        pattern = r"""<script\b[^>]*type=["']application/ld\+json["'][^>]*>(.*?)</script\s*>"""
        for match in re.finditer(pattern, document, re.IGNORECASE | re.DOTALL):
            try:
                data = json.loads(html.unescape(match.group(1)))
            except (TypeError, ValueError):
                continue
            pending = data if isinstance(data, list) else [data]
            while pending:
                item = pending.pop()
                if isinstance(item, list):
                    pending.extend(item)
                elif isinstance(item, dict):
                    body = item.get("articleBody")
                    if isinstance(body, str):
                        clean = re.sub(r"<[^>]+>", " ", html.unescape(body))
                        clean = " ".join(clean.split())
                        if len(clean) >= 100:
                            bodies.append(clean)
                    pending.extend(
                        value for key, value in item.items()
                        if key in ("@graph", "mainEntity", "mainEntityOfPage")
                        and isinstance(value, (dict, list))
                    )
        return " ".join(bodies)[:12_000]

    def _resolve_google_news_article_url(self, result):
        """Find a publisher URL when Google News supplies an aggregator link.

        Google News RSS links sometimes cannot be fetched directly by lightweight
        clients. Search the exact headline for a publisher result instead of
        repeatedly trying the aggregator URL.
        """
        original_url = result.get("url", "")
        host = (urlparse(original_url).hostname or "").casefold()
        if host not in {"news.google.com", "www.news.google.com"}:
            return original_url

        title = " ".join(str(result.get("title", "")).split()).strip()
        if not title:
            return original_url

        for search_method in (self._search_duckduckgo, self._search_bing_news):
            try:
                candidates = search_method(title, 5)
            except (URLError, HTTPError, TimeoutError, OSError, ValueError, ET.ParseError):
                continue
            for candidate in candidates:
                candidate_url = candidate.get("url", "")
                candidate_host = (urlparse(candidate_url).hostname or "").casefold()
                if (
                    candidate_url
                    and candidate_host not in {
                        "news.google.com", "www.google.com", "google.com",
                        "bing.com", "www.bing.com", "duckduckgo.com",
                        "html.duckduckgo.com",
                    }
                ):
                    return candidate_url
        return original_url

    def _read_article(self, url):
        """Fetch a small public HTML page, following only safe public redirects."""
        if not self._is_public_article_url(url):
            return ""

        class _SafeRedirectHandler(HTTPRedirectHandler):
            def redirect_request(self, req, fp, code, msg, headers, newurl):
                if not WebSearchAgent._is_public_article_url(newurl):
                    return None
                return super().redirect_request(req, fp, code, msg, headers, newurl)

        request = Request(
            url,
            headers={
                "User-Agent": "Mozilla/5.0 (compatible; ZoraAI/1.0)",
                "Accept": "text/html,application/xhtml+xml",
            },
        )
        try:
            opener = build_opener(_SafeRedirectHandler)
            with opener.open(request, timeout=8) as response:
                content_type = response.headers.get("Content-Type", "").lower()
                if "text/html" not in content_type and "application/xhtml+xml" not in content_type:
                    return ""
                raw = response.read(750_000)
            document = raw.decode("utf-8", errors="replace")
            parser = _ArticleParser()
            parser.feed(document)
            paragraph_text = " ".join(parser.paragraphs)
            if len(paragraph_text) >= 300:
                return paragraph_text[:12_000]

            # Many publishers place story text in named article containers,
            # with nested divs rather than ordinary paragraph tags.
            container_parser = _ArticleContainerParser()
            container_parser.feed(document)
            container_text = container_parser.text()
            if len(container_text) >= 300:
                return container_text[:12_000]

            # Some publishers use schema.org articleBody containers instead.
            body_parser = _ArticleBodyParser()
            body_parser.feed(document)
            marked_body = body_parser.text()
            if len(marked_body) >= 300:
                return marked_body[:12_000]

            # Structured metadata is often available even when page markup is sparse.
            jsonld_text = self._jsonld_article_text(document)
            return jsonld_text or paragraph_text[:12_000] or container_text[:12_000] or marked_body[:12_000]
        except (URLError, HTTPError, TimeoutError, OSError, ValueError):
            return ""

    def _get_search_results(self, query, limit):
        """Try search providers in order and return their structured results."""
        for provider, search_method in (
            ("DuckDuckGo", self._search_duckduckgo),
            ("Bing News", self._search_bing_news),
            ("Google News", self._search_google_news),
        ):
            try:
                results = search_method(query, limit)
                if results:
                    return provider, results
            except (URLError, HTTPError, TimeoutError, OSError, ValueError, ET.ParseError):
                continue
        return None, []

    @staticmethod
    def _summarize_article_text(text, query, max_points=3):
        """Select useful sentences from fetched article text without inventing facts."""
        sentences = re.split(r"(?<=[.!?])\s+", " ".join(text.split()))
        stop_words = {
            "what", "when", "where", "which", "who", "why", "how", "the",
            "and", "for", "with", "from", "about", "this", "that", "latest",
            "news", "simple", "words", "explain", "into", "their", "they",
            "them", "have", "has", "was", "were", "are", "will", "would",
            "could", "should", "after", "before", "over", "under", "also",
        }
        terms = {
            word.casefold()
            for word in re.findall(r"[a-zA-Z0-9]{4,}", query)
            if word.casefold() not in stop_words
        }
        ranked = []
        for index, sentence in enumerate(sentences):
            sentence = sentence.strip()
            if len(sentence) < 35:
                continue
            words = set(re.findall(r"[a-zA-Z0-9]{4,}", sentence.casefold()))
            score = len(terms.intersection(words))
            if index == 0:
                score += 0.25
            if len(sentence) > 420:
                sentence = sentence[:417].rsplit(" ", 1)[0] + "..."
            ranked.append((score, index, sentence))
        ranked.sort(key=lambda item: (-item[0], item[1]))
        chosen = sorted(ranked[:max_points], key=lambda item: item[1])
        return [item[2] for item in chosen]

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
        """Explain news using fetched article paragraphs, falling back to snippets."""
        query = " ".join(str(query).split()).strip()
        if not query:
            return "Please tell me what you want explained."
        query = query[:200]
        limit = max(1, min(int(limit), 5))

        provider, results = self._get_search_results(query, limit)
        if not results:
            return (
                "I couldn't reach the web search services right now. "
                "Please try again later."
            )

        lines = ["Simple explanation of " + query + ":", "Search source: " + provider]
        articles_read = 0
        for result in results[:3]:
            title = html.unescape(result.get("title", "")).strip()
            article_url = self._resolve_google_news_article_url(result)
            article_text = self._read_article(article_url)
            if not article_text:
                continue
            points = self._summarize_article_text(article_text, query, max_points=2)
            if not points:
                continue
            articles_read += 1
            lines.append("")
            lines.append(title)
            for point in points:
                lines.append("- " + point)

        if articles_read:
            lines.append("")
            lines.append(
                "Summary is based on readable article paragraphs, not just headlines. "
                "Some publisher pages may block automated reading or require a subscription."
            )
        else:
            lines.append("")
            lines.append("I could not read the full article pages, so here are the available snippets:")
            for result in results[:3]:
                title = html.unescape(result.get("title", "")).strip()
                snippet = html.unescape(result.get("snippet", "")).strip()
                snippet = re.sub(r"<[^>]+>", " ", snippet)
                snippet = " ".join(snippet.split())
                if title:
                    lines.append("- " + title + (": " + snippet[:280] if snippet else ""))
            lines.append("These are snippets only, not full-article summaries.")

        return "\n".join(lines)

    def search(self, query, limit=5):
        query = " ".join(str(query).split()).strip()
        if not query:
            return "Please tell me what to search for."
        query = query[:200]
        limit = max(1, min(int(limit), 5))

        provider, results = self._get_search_results(query, limit)
        if not results:
            return (
                "I couldn't reach the web search services right now. "
                "Please try again later."
            )

        lines = [
            "Web search results for: " + query,
            "Search source: " + provider,
            self._summarize_results(results),
        ]
        for index, result in enumerate(results, 1):
            lines.append(str(index) + ". " + html.unescape(result.get("title", "")))
            snippet = html.unescape(result.get("snippet", "")).strip()
            if snippet:
                lines.append("   " + re.sub(r"<[^>]+>", " ", snippet))
            lines.append("   " + result.get("url", ""))

        lines.append(
            "Ask 'Explain " + query + " in simple words' to get an article-based summary."
        )
        return "\n".join(lines)
