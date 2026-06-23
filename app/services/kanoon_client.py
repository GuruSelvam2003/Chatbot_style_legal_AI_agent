"""Client for Indian Kanoon: uses the official API when a key is configured,
otherwise falls back to scraping the public website's HTML.
"""
import re
import requests
from bs4 import BeautifulSoup

from app.config import settings
from app.models import SearchResult

API_BASE = "https://api.indiankanoon.org"
WEB_BASE = "https://indiankanoon.org"

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)


class KanoonClient:
    def __init__(self):
        self.api_key = settings.indiankanoon_api_key

    def _use_api(self) -> bool:
        return bool(self.api_key)

    def search(self, query: str, page: int = 0) -> list[SearchResult]:
        if self._use_api():
            return self._search_api(query, page)
        return self._search_scrape(query, page)

    def get_document(self, doc_id: str) -> dict:
        """Returns {title, text, source_url}"""
        if self._use_api():
            return self._get_document_api(doc_id)
        return self._get_document_scrape(doc_id)

    # ---------------- API-backed implementations ----------------

    def _search_api(self, query: str, page: int) -> list[SearchResult]:
        url = f"{API_BASE}/search/"
        headers = {"Authorization": f"Token {self.api_key}"}
        resp = requests.post(
            url, headers=headers, params={"formInput": query, "pagenum": page}
        )
        resp.raise_for_status()
        data = resp.json()

        results = []
        for doc in data.get("docs", []):
            results.append(
                SearchResult(
                    doc_id=str(doc.get("tid")),
                    title=_clean_html(doc.get("title", "")),
                    court=doc.get("docsource"),
                    date=doc.get("publishdate"),
                    snippet=_clean_html(doc.get("headline", "")),
                    source_url=f"{WEB_BASE}/doc/{doc.get('tid')}/",
                )
            )
        return results

    def _get_document_api(self, doc_id: str) -> dict:
        url = f"{API_BASE}/doc/{doc_id}/"
        headers = {"Authorization": f"Token {self.api_key}"}
        resp = requests.post(url, headers=headers)
        resp.raise_for_status()
        data = resp.json()
        return {
            "title": _clean_html(data.get("title", "")),
            "text": _clean_html(data.get("doc", "")),
            "source_url": f"{WEB_BASE}/doc/{doc_id}/",
        }

    # ---------------- Scraping fallback implementations ----------------

    def _search_scrape(self, query: str, page: int) -> list[SearchResult]:
        url = f"{WEB_BASE}/search/"
        params = {"formInput": query, "pagenum": page}
        resp = requests.get(
            url, params=params, headers={"User-Agent": USER_AGENT}, timeout=20
        )
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "lxml")

        results = []
        for result_div in soup.select("article.result"):
            title_tag = result_div.select_one("h4.result_title a")
            if not title_tag:
                continue
            href = title_tag.get("href", "")
            doc_id_match = re.search(r"/doc(?:fragment)?/(\d+)/", href)
            if not doc_id_match:
                continue
            doc_id = doc_id_match.group(1)

            snippet_tag = result_div.select_one("div.headline")
            cite_tag = result_div.select_one("span.docsource")

            results.append(
                SearchResult(
                    doc_id=doc_id,
                    title=title_tag.get_text(strip=True),
                    court=cite_tag.get_text(strip=True) if cite_tag else None,
                    date=None,
                    snippet=snippet_tag.get_text(" ", strip=True)
                    if snippet_tag
                    else None,
                    source_url=f"{WEB_BASE}/doc/{doc_id}/",
                )
            )
        return results

    def _get_document_scrape(self, doc_id: str) -> dict:
        url = f"{WEB_BASE}/doc/{doc_id}/"
        resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=20)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "lxml")

        title_tag = soup.select_one("h2.doc_title") or soup.select_one("h2")
        title = title_tag.get_text(strip=True) if title_tag else f"Document {doc_id}"

        content_tag = soup.select_one("div.akoma-ntoso") or soup.select_one("div.judgments")
        if content_tag:
            text = content_tag.get_text("\n", strip=True)
        else:
            text = soup.get_text("\n", strip=True)

        return {"title": title, "text": text, "source_url": url}


def _clean_html(raw: str) -> str:
    return BeautifulSoup(raw, "lxml").get_text(" ", strip=True)
