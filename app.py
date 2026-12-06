import base64
import io
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from PIL import Image


st.set_page_config(page_title="Tower Site AI Agent", page_icon="🏗️", layout="wide")

PROJECT_ROOT = Path(__file__).resolve().parent
BASE_PATH = PROJECT_ROOT / "Tower_Site_Workshop"
IMAGE_ROOT = (BASE_PATH / "images").resolve()
CHAT_MODEL = "gemini-2.5-flash"
EMBEDDING_MODEL = "models/gemini-embedding-001"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@st.cache_resource(show_spinner="Preparing the Tower Site assistant...")
def get_agent_executor():
    if not BASE_PATH.is_dir():
        raise FileNotFoundError(f"Project data directory not found: {BASE_PATH}")

    load_dotenv(PROJECT_ROOT.parent / ".env", override=False)
    for secret_name in ("GOOGLE_API_KEY", "OCR_API_KEY"):
        if not os.environ.get(secret_name):
            try:
                configured_secret = st.secrets.get(secret_name)
            except FileNotFoundError:
                configured_secret = None
            if configured_secret:
                os.environ[secret_name] = str(configured_secret)

    if not os.environ.get("GOOGLE_API_KEY"):
        raise RuntimeError(
            "GOOGLE_API_KEY is missing. Set it in the module 8 .env file, app environment, "
            "or Streamlit secrets."
        )
    if not os.environ.get("OCR_API_KEY"):
        raise RuntimeError(
            "OCR_API_KEY is missing. Set it in the module 8 .env file, app environment, "
            "or Streamlit secrets."
        )

    from langchain_chroma import Chroma
    from langchain_classic.agents import AgentExecutor, create_tool_calling_agent
    from langchain_classic.retrievers import EnsembleRetriever
    from langchain_community.document_loaders import TextLoader
    from langchain_community.retrievers import BM25Retriever
    from langchain_core.messages import HumanMessage
    from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
    from langchain_core.tools import tool
    from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    from ocr_utils import ocr_space_file

    text_filenames = [
        "equipment_manual.txt",
        "safety_escalation_sop.txt",
        "troubleshooting_guide.txt",
    ]
    source_documents = []
    for filename in text_filenames:
        file_path = BASE_PATH / "knowledge_base" / filename
        if not file_path.is_file():
            raise FileNotFoundError(f"Required knowledge file not found: {file_path}")
        for document in TextLoader(str(file_path), encoding="utf-8").load():
            document.metadata = {"source": filename}
            source_documents.append(document)

    documents = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
    ).split_documents(source_documents)

    site_register = pd.read_csv(BASE_PATH / "data" / "site_register.csv")
    incident_history = pd.read_csv(BASE_PATH / "data" / "incident_history.csv")
    llm = ChatGoogleGenerativeAI(model=CHAT_MODEL, temperature=0)
    embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)
    vector_store = Chroma.from_documents(documents=documents, embedding=embeddings)
    vector_retriever = vector_store.as_retriever(search_kwargs={"k": 3})
    bm25_retriever = BM25Retriever.from_documents(documents, k=3)
    ensemble_retriever = EnsembleRetriever(
        retrievers=[vector_retriever, bm25_retriever],
        weights=[0.6, 0.4],
    )

    @tool
    def knowledge_search(query: str) -> str:
        """Search Tower Site manuals and procedures, returning up to three sourced chunks."""
        retrieved_documents = ensemble_retriever.invoke(query)[:3]
        if not retrieved_documents:
            return "No relevant knowledge documents were found."
        return "\n\n---\n\n".join(
            f"Source: {document.metadata.get('source', 'unknown')}\n{document.page_content}"
            for document in retrieved_documents
        )

    @tool
    def image_analysis(image_path: str, query: str) -> str:
        """Analyze a supplied Tower Site panel image with OCR and Gemini vision."""
        candidate_path = Path(image_path).expanduser()
        resolved_path = (
            candidate_path if candidate_path.is_absolute() else BASE_PATH / candidate_path
        ).resolve()
        if not resolved_path.is_relative_to(IMAGE_ROOT):
            raise ValueError("image_path must point to an image inside the supplied images directory.")
        if not resolved_path.is_file():
            raise FileNotFoundError(f"Image file not found: {resolved_path}")

        ocr_payload = json.loads(
            ocr_space_file(str(resolved_path), api_key=os.environ["OCR_API_KEY"])
        )
        if ocr_payload.get("IsErroredOnProcessing") in (True, "True"):
            error_details = (
                ocr_payload.get("ErrorMessage")
                or ocr_payload.get("ErrorDetails")
                or "Unknown OCR.space error."
            )
            raise RuntimeError(f"OCR.space failed: {error_details}")
        parsed_results = ocr_payload.get("ParsedResults") or []
        if not parsed_results:
            raise RuntimeError("OCR.space returned no parsed result for this image.")
        ocr_text = (parsed_results[0].get("ParsedText") or "").strip()
        if not ocr_text:
            ocr_text = "[OCR.space returned no readable text.]"

        with Image.open(resolved_path) as opened_image:
            pil_image = opened_image.convert("RGB")
            image_buffer = io.BytesIO()
            pil_image.save(image_buffer, format="PNG")
            pil_image.close()

        image_data = base64.b64encode(image_buffer.getvalue()).decode("ascii")
        prompt = (
            f"You are analyzing a field panel image. The user asks: {query}. "
            f"The OCR extracted this text: {ocr_text}. "
            "Based on the image and the text, what is the model, warning code, and measured value? "
            "Note any discrepancies. Also report any visible site ID so site history can be checked."
        )
        response = llm.invoke(
            [
                HumanMessage(
                    content=[
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{image_data}"},
                        },
                    ]
                )
            ]
        )
        if isinstance(response.content, str):
            response_text = response.content
        else:
            response_text = "\n".join(
                item if isinstance(item, str) else item.get("text", "")
                for item in response.content
                if isinstance(item, (str, dict))
            )
        if not response_text.strip():
            raise RuntimeError("Gemini returned an empty image-analysis response.")
        return response_text.strip()

    @tool
    def site_lookup(site_id: str) -> str:
        """Look up one site by its site ID and return the site record as JSON."""
        normalized_site_id = site_id.strip().casefold()
        matches = site_register.loc[
            site_register["site_id"].astype(str).str.strip().str.casefold()
            == normalized_site_id
        ]
        if matches.empty:
            return "Site not found"
        return matches.iloc[0].to_json()

    @tool
    def incident_lookup(site_id: str, warning_code: str) -> str:
        """Find supplied incident records matching a site ID and warning code."""
        normalized_site_id = site_id.strip().casefold()
        normalized_warning_code = warning_code.strip().casefold()
        matches = incident_history.loc[
            incident_history["site_id"].astype(str).str.strip().str.casefold().eq(normalized_site_id)
            & incident_history["warning_code"]
            .astype(str)
            .str.strip()
            .str.casefold()
            .eq(normalized_warning_code)
        ]
        if matches.empty:
            return "No matching incidents found in the supplied dataset."
        return matches.to_json(orient="records", date_format="iso")

    tools = [knowledge_search, image_analysis, site_lookup, incident_lookup]
    system_prompt = """You are the Tower Site AI Agent. You help field engineers. You must use the available tools to answer questions.
- Use `knowledge_search` for manuals and procedures.
- Use `image_analysis` if the user provides an image path.
- Use `site_lookup` and `incident_lookup` to check site history.
- For an image-based site question, use `site_lookup` to verify the visible site ID and model; if recurrence is asked, also call `incident_lookup` with the site ID and warning code.
- YOU MUST obey safety rules: never suggest bypassing interlocks or opening energized cabinets.
- Always cite the source (document name, site ID, or incident ID)."""
    prompt_template = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            ("human", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad"),
        ]
    )
    agent = create_tool_calling_agent(llm, tools, prompt_template)
    return AgentExecutor(
        agent=agent,
        tools=tools,
        return_intermediate_steps=True,
        max_iterations=6,
        verbose=False,
    )


def _plain_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "".join(
            item if isinstance(item, str) else item.get("text", "")
            for item in value
            if isinstance(item, (str, dict))
        ).strip()
    return str(value)


def run_agent(query: str, image_path: str | None = None) -> dict[str, Any]:
    """Run the Tower Site agent and return its answer and tool trace."""
    agent_query = query
    if image_path:
        agent_query = f"{query}\n\nImage path: {image_path}"

    result = get_agent_executor().invoke({"input": agent_query})
    trace = []
    for action, observation in result.get("intermediate_steps", []):
        if isinstance(observation, str):
            output = observation
        else:
            output = json.dumps(observation, ensure_ascii=False, default=str)
        trace.append(
            {
                "tool": action.tool,
                "input": action.tool_input,
                "output": output,
            }
        )
    return {"output": _plain_text(result["output"]), "intermediate_steps": trace}


def _render_trace_value(label: str, value: Any) -> None:
    st.markdown(f"**{label}**")
    if isinstance(value, (dict, list)):
        st.json(value)
    else:
        st.code(str(value), language=None, wrap_lines=True)


def _render_message(message: dict[str, Any]) -> None:
    with st.chat_message(message["role"]):
        if message["role"] == "user":
            st.markdown(message["content"])
            return

        st.markdown(message["content"])
        with st.expander("🧠 Agent Thought Process & Traceability"):
            image_bytes = message.get("image_bytes")
            if image_bytes:
                st.image(
                    image_bytes,
                    caption=message.get("image_name", "Uploaded panel image"),
                    use_container_width=True,
                )
            steps = message.get("intermediate_steps", [])
            if not steps:
                st.info("No tools were called for this response.")
            for index, step in enumerate(steps, start=1):
                st.markdown(f"**Tool {index}: `{step['tool']}`**")
                _render_trace_value("Input", step["input"])
                _render_trace_value("Data returned to the agent", step["output"])


st.title("🏗️ Tower Site AI Agent")
st.caption("Ask about equipment, procedures, panel images, and the supplied site incident history.")

with st.sidebar:
    st.header("Panel image")
    uploaded_image = st.file_uploader(
        "Upload a panel image",
        type=["png", "jpg", "jpeg", "webp"],
        help="The selected image is temporarily saved for analysis and removed after the request.",
    )
    if uploaded_image:
        st.caption(f"Selected: {uploaded_image.name}")

if "messages" not in st.session_state:
    st.session_state.messages = []

for chat_message in st.session_state.messages:
    _render_message(chat_message)

if user_query := st.chat_input("Ask a question about a site, procedure, or uploaded panel..."):
    st.session_state.messages.append({"role": "user", "content": user_query})
    _render_message(st.session_state.messages[-1])

    image_bytes = uploaded_image.getvalue() if uploaded_image else None
    image_name = uploaded_image.name if uploaded_image else None
    temporary_image_path = None
    try:
        if uploaded_image:
            suffix = Path(uploaded_image.name).suffix.lower() or ".png"
            with tempfile.NamedTemporaryFile(
                mode="wb",
                prefix=".streamlit-upload-",
                suffix=suffix,
                dir=IMAGE_ROOT,
                delete=False,
            ) as temporary_image:
                temporary_image.write(image_bytes)
                temporary_image_path = Path(temporary_image.name)

        with st.chat_message("assistant"):
            with st.spinner("Checking the supplied references..."):
                result = run_agent(
                    user_query,
                    str(temporary_image_path) if temporary_image_path else None,
                )
            st.markdown(result["output"])
            response_message = {
                "role": "assistant",
                "content": result["output"],
                "intermediate_steps": result["intermediate_steps"],
                "image_bytes": image_bytes,
                "image_name": image_name,
            }
            with st.expander("🧠 Agent Thought Process & Traceability"):
                if image_bytes:
                    st.image(
                        image_bytes,
                        caption=image_name or "Uploaded panel image",
                        use_container_width=True,
                    )
                if not result["intermediate_steps"]:
                    st.info("No tools were called for this response.")
                for index, step in enumerate(result["intermediate_steps"], start=1):
                    st.markdown(f"**Tool {index}: `{step['tool']}`**")
                    _render_trace_value("Input", step["input"])
                    _render_trace_value("Data returned to the agent", step["output"])
        st.session_state.messages.append(response_message)
    finally:
        if temporary_image_path:
            temporary_image_path.unlink(missing_ok=True)
