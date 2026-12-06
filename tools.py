from langchain.tools import tool 
import requests
from bs4 import BeautifulSoup
from tavily import TavilyClient
import os 
from dotenv import load_dotenv
from rich import print
load_dotenv()

def tavily_results(query: str, *, limit: int = 5, read_pages: bool = False, preferred_domains: tuple[str, ...] = ()) -> list[dict]:
    """Return provider results for both the original tool and the web worker."""
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        raise ValueError("Set TAVILY_API_KEY before searching the web.")
    client = TavilyClient(api_key=api_key)
    options = {"include_raw_content": "text", "timeout": 20, "fetch_timeout": 8} if read_pages else {}
    if preferred_domains:
        options.update(include_domains=list(preferred_domains), include_domains_mode="prefer")
    return client.search(query=query, max_results=limit, **options)["results"]

@tool
def web_search(query : str) -> str:
    """Search the web for recent and reliable information on a topic . Returns Titles , URLs and snippets."""
    results = tavily_results(query)

    out = []

    for r in results:
        out.append(
            f"Title: {r['title']}\nURL: {r['url']}\nSnippet: {r['content'][:300]}\n"
        )
    
    return "\n----\n".join(out)

@tool
def scrape_url(url: str) -> str:
    """Scrape and return clean text content from a given URL for deeper reading."""
    try:
        resp = requests.get(url, timeout=8, headers={"User-Agent": "Mozilla/5.0"})
        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer"]):
            tag.decompose()
        return soup.get_text(separator=" ", strip=True)[:3000]
    except Exception as e:
        return f"Could not scrape URL: {str(e)}"