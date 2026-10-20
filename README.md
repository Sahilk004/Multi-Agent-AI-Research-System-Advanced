# 🔎 Multi-Agent AI Research System

A multi-agent AI pipeline built with **LangChain** that takes a topic, researches it on the web, reads the best source in depth, writes a structured report, and then critiques that report, all automatically. Comes with both a **Streamlit web app** and a **command-line interface**.

---

## ✨ Features

- **Four-stage agent pipeline**: search → read → write → critique
- **Live web search** powered by [Tavily](https://tavily.com)
- **Web scraping** of the most relevant source for deeper context
- **Structured reports** with Introduction, Key Findings, Conclusion and Sources
- **Critic feedback** with a score out of 10, strengths, and areas to improve
- **Streamlit UI** with live progress, per-step timings, example topics, session history, and Markdown download
- **CLI mode** for quick runs straight from the terminal

---

## 🧠 How It Works

```
        ┌──────────────┐     ┌──────────────┐     ┌──────────────┐     ┌──────────────┐
Topic ─▶│ Search Agent │ ──▶ │ Reader Agent │ ──▶ │    Writer    │ ──▶ │    Critic    │ ──▶ Report + Feedback
        │ (web_search) │     │(scrape_url)  │     │   (chain)    │     │   (chain)    │
        └──────────────┘     └──────────────┘     └──────────────┘     └──────────────┘
```

| Step | Component | Type | What it does |
|------|-----------|------|--------------|
| 1 | **Search Agent** | Agent + `web_search` tool | Queries Tavily and returns titles, URLs and snippets for the top 5 results |
| 2 | **Reader Agent** | Agent + `scrape_url` tool | Picks the most relevant URL from the search results and scrapes its text |
| 3 | **Writer** | Prompt → LLM → parser chain | Combines search results and scraped content into a detailed report |
| 4 | **Critic** | Prompt → LLM → parser chain | Reviews the report and returns a score, strengths, improvements and a one-line verdict |

All steps use **OpenAI `gpt-4o-mini`** at `temperature=0`.

---

## 📁 Project Structure

```
.
├── agents.py          # LLM setup, search/reader agents, writer & critic chains
├── tools.py           # web_search (Tavily) and scrape_url (requests + BeautifulSoup) tools
├── pipeline.py        # CLI pipeline runner
├── app.py             # Streamlit web interface
├── requirements.txt   # Python dependencies
└── .env               # API keys (you create this, not committed)
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.10+
- An [OpenAI API key](https://platform.openai.com/api-keys)
- A [Tavily API key](https://app.tavily.com) (free tier available)

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
source venv/bin/activate        # macOS / Linux
venv\Scripts\activate           # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
pip install streamlit
```

> **Note:** `streamlit` is required for the web app. Add it to `requirements.txt` if it isn't already there.

### 4. Set up environment variables

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=your_openai_api_key
TAVILY_API_KEY=your_tavily_api_key
```

---

## ▶️ Usage

### Web app (Streamlit)

```bash
streamlit run app.py
```

Then open the URL shown in your terminal (usually http://localhost:8501), enter a topic or click an example, and hit **Run**.

The app shows:

- 📘 **Final Report**
- 🧐 **Critic Feedback**
- 🔎 **Search Results**
- 📄 **Scraped Content**
- ⏱️ Per-step timings, plus a button to download the report as `.md`

### Command line

```bash
python pipeline.py
```

You'll be prompted for a topic, and each step's output is printed to the terminal.

### As a Python module

```python
from pipeline import run_research_pipeline

state = run_research_pipeline("Impact of AI on healthcare")

print(state["report"])
print(state["feedback"])
```

The returned `state` dict contains `search_results`, `scraped_content`, `report` and `feedback`.

---

## 💡 Example Topics

- Latest advances in quantum computing
- Impact of AI on healthcare
- Future of renewable energy in India

---

## ⚙️ Configuration

| What | Where | Default |
|------|-------|---------|
| LLM model & temperature | `agents.py` | `gpt-4o-mini`, `0` |
| Number of search results | `tools.py` (`max_results`) | `5` |
| Snippet length | `tools.py` | 300 characters |
| Scraped text limit | `tools.py` | 3000 characters |
| Scrape timeout | `tools.py` | 8 seconds |
| Report structure / critic format | `agents.py` (prompt templates) | Intro, Key Findings, Conclusion, Sources |

---

## ⚠️ Limitations

- The reader agent scrapes **one** URL, chosen from the first 800 characters of the search results.
- Scraped content is truncated to 3,000 characters, so very long pages are only partially read.
- Pages that need JavaScript rendering or block bots may fail to scrape (the tool returns an error message instead of crashing).
- Report quality depends on the sources Tavily returns; always verify important claims.

---

## 🛣️ Roadmap Ideas

- Scrape multiple sources in parallel
- Feedback loop: let the writer revise the report based on the critic's notes
- FastAPI backend for programmatic access
- Export to PDF / DOCX
- Support for other LLM providers

---

## 🧰 Tech Stack

- [LangChain](https://python.langchain.com/) & [LangGraph](https://langchain-ai.github.io/langgraph/)
- [OpenAI](https://platform.openai.com/) 
- [Tavily](https://tavily.com) for web search
- [BeautifulSoup](https://www.crummy.com/software/BeautifulSoup/) + Requests for scraping
- [Streamlit](https://streamlit.io) for the UI
- [Rich](https://github.com/Textualize/rich) for terminal output

---

## 📄 License

This project is licensed under the MIT License. See the `LICENSE` file for details.

---

## 🙌 Contributing

Issues and pull requests are welcome. Feel free to open an issue to discuss what you'd like to change.