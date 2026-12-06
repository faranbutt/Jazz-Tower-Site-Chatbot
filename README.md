# Tower Site AI Agent

A Streamlit-hosted, tool-using multimodal agent for the fictional Tower Site workshop dataset. It uses Gemini, hybrid Chroma/BM25 retrieval, OCR.space image analysis, and read-only site/incident CSV lookups.

## Run locally

Use Python 3.14 (matching the Streamlit Community Cloud runtime shown in the deployment logs) and install:

```bash
python -m pip install -r requirements.txt
```

Set `GOOGLE_API_KEY` and `OCR_API_KEY` in the parent module 8 `.env` file or the shell environment, then launch:

```bash
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Put this Project 4 folder in a GitHub repository. The app entry point is `app.py`.
2. In Streamlit Community Cloud, create an app from that repository and select `app.py` as the entry point. Select Python 3.14 in the app's Python version settings; the `runtime.txt` also records this runtime.
3. In the app's **Settings → Secrets**, add the keys in TOML format:

   ```toml
   GOOGLE_API_KEY = "your-Google-API-key"
   OCR_API_KEY = "your-OCR.space-API-key"
   ```

4. Save and wait for the build to complete. Share the resulting `https://...streamlit.app` URL.

Never commit `.env` or `.streamlit/secrets.toml`. The app needs Google and OCR.space credentials at runtime. Uploaded images and all workshop records are sent to the configured OCR.space/Gemini services for processing. The dataset itself is fictional training content, and the app does not connect to production systems.

## Limitations

- Streamlit Community Cloud's filesystem is ephemeral; the vector index is rebuilt when the app starts/restarts.
- Gemini and OCR.space quotas, rate limits, and availability depend on the configured accounts.
- This is a training demo, not operational field guidance or a production monitoring system.
