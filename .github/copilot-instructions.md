# Project: Tower Site AI Agent (LangChain + Gemini)
## Overview
An agentic multimodal RAG application for field engineers. The agent routes user queries to specific tools: Advanced RAG (manuals), Multimodal Analysis (OCR + Gemini Vision), and Structured Lookup (CSV databases).

## Tech Stack
- Python 3.10+
- LangChain (Core, Agent Executor, Google GenAI)
- Google Gemini (`gemini-2.5-flash`) for LLM and Vision
- ChromaDB for vector search
- rank_bm25 for keyword search
- OCR.space API for image text extraction (avoid local Tesseract)
- Streamlit for UI

## Architecture Rules
- **Agentic Routing**: Use `create_openai_tools_agent` (or LangChain equivalent for Gemini).
- **Tools**: Create exactly 4 tools:
  1. `knowledge_search`: Hybrid RAG (BM25 + Chroma) for `.txt` files.
  2. `image_analysis`: Takes an image path, calls OCR.space, and passes both the OCR text and the base64 image to Gemini 2.5 Flash for visual analysis.
  3. `site_register_lookup`: Uses Pandas to query `site_register.csv` by `site_id`.
  4. `incident_history_lookup`: Uses Pandas to query `incident_history.csv` by `site_id` and `warning_code`.
- **Safety**: Strictly adhere to the `safety_escalation_sop.txt`. The agent must refuse unsafe instructions (e.g., bypassing interlocks).
- **Traceability**: The AgentExecutor must return intermediate steps so the UI can display the thought process, tool used, and retrieved data.