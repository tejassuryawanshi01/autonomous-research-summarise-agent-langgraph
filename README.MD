# 🤖 Autonomous Research & Summarise Agent

An end-to-end **Autonomous AI Agent** built with **LangGraph**, **Google Gemini (`gemini-3.5-flash-lite`)**, and **Streamlit**. The agent autonomously decides when to search the web, verify summary word counts, and save downloadable `.txt` reports while maintaining multi-turn conversation memory and input/output safety guardrails.

## ✨ Key Features

- **Agentic ReAct Loop (LangGraph):** Dynamically routes between reasoning (`agent`) and tool execution (`tools`) nodes.
- **3 Safe Custom Tools:**
  1. `web_research`: Fetches real-time search results via DuckDuckGo (`ddgs`).
  2. `count_words`: Accurately calculates word counts for generated summaries.
  3. `save_summary_report`: Saves summaries safely inside `saved_reports/` with path-traversal protection (`os.path.basename`).
- **Multi-Turn Memory:** Uses LangGraph's `MemorySaver` with unique per-user UUID session threads.
- **Guardrails & Grounding:** Blocks prompt-injection attempts before hitting the LLM and restricts answers to verified search results.
- **Real-Time Streaming & Observability:** Streams live tool execution status (`st.status`), word-by-word response tokens, and end-to-end request latency.

## 🛠️ Tech Stack

- **Framework:** LangGraph, LangChain
- **LLM:** Google Gemini (`gemini-3.5-flash-lite`)
- **Frontend UI:** Streamlit
- **Search Tool:** DuckDuckGo Search (`ddgs`)

## 🚀 Quickstart

1. **Clone the repository & install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```
2. **Set up your API key:**
   Create a `.env` file in the root directory:

   ```env
   GEMINI_API_KEY=your_gemini_api_key_here
   ```
3. **Run the Streamlit app:**

   ```bash
   streamlit run app.py
   ```
