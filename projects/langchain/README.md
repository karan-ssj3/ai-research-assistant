# AI Research Assistant (LangChain + Streamlit)

This project is a **Streamlit web app** that helps you summarize content (custom text, PDFs, or a web URL), optionally **extract key concepts**, and optionally generate **audio playback** of summaries.

It uses **LangChain + OpenAI** for summarization (and concept extraction), and a small set of utilities for scraping and text-to-speech.

## Tech stack

- **Runtime**: Python 3.9 (a local virtualenv is present in this folder via `bin/`, `lib/`, `pyvenv.cfg`)
- **UI**: Streamlit (`streamlit_app.py`)
- **LLM orchestration**: LangChain (`langchain`, `langchain-core`, `langchain_openai`)
- **LLM provider**: OpenAI (`openai`)
- **Config**: `python-dotenv` (`load_dotenv()` reads `.env`)
- **PDF parsing**: `PyPDF2`
- **Web scraping / content extraction**: `trafilatura` (utility wrapper in `utils.py`)
- **Text-to-speech**: `gTTS` (utility wrapper in `utils.py`)
- **Charts / data tooling**: `pandas`, `matplotlib` (used in parts of `streamlit_app.py`)
- **Optional / present deps**: `faiss-cpu`, `transformers`, `langchain-huggingface` (installed; not central to the current app flow)

## Repository layout (important files)

- `streamlit_app.py`
  - Main Streamlit application (sidebar inputs, summary generation, concept extraction, audio playback, chat). The file contains earlier commented-out prototype iterations at the top; the live code begins around line 364.
- `template.json`
  - A LangChain prompt template loaded via `langchain_core.prompts.load_prompt("template.json")`.
- `utils.py`
  - `scrape_url(url)`: fetches and extracts main article text from a URL via `trafilatura`.
  - `text_to_audio_stream(text)`: converts text to an in-memory MP3 stream via `gTTS`.
- `demo.py`
  - A second Streamlit-based variant / earlier prototype of the UI flow.
- `prompt_generator.py`
  - Script that defines a `PromptTemplate` and saves it to `template.json`.
- `prompt_ui.py`
  - Older / commented Streamlit UI experiments (kept as reference).

## Configuration

The app expects your OpenAI key at runtime:

- **Required**: `OPENAI_API_KEY`
- **Optional (LangSmith tracing)**: `LANGCHAIN_API_KEY`, `LANGCHAIN_TRACING_V2`, `LANGCHAIN_ENDPOINT`

### Recommended `.env`

Copy `.env.example` to `.env` and fill in your values:

```dotenv
OPENAI_API_KEY=sk-...
LANGCHAIN_API_KEY=
LANGCHAIN_TRACING_V2=true
LANGCHAIN_ENDPOINT=https://api.smith.langchain.com
```

`.env` is listed in `.gitignore` and will never be committed. `streamlit_app.py` calls `load_dotenv()` early, so these are available via `os.getenv(...)`.

## Setup & How to run

**1. Clone and enter the project:**

```bash
git clone <your-repo-url>
cd langchain
```

**2. Create and activate a virtual environment:**

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
```

**3. Install dependencies:**

```bash
pip install -r requirements.txt
```

**4. Configure secrets:**

```bash
cp .env.example .env
# Edit .env and fill in your OPENAI_API_KEY
```

**5. Run the app:**

```bash
streamlit run streamlit_app.py
```

Then open the local URL that Streamlit prints (typically `http://localhost:8501`).

## Architecture (under the hood)

At a high level, the app is a **single-process Streamlit server** with a few “pipelines” implemented as Python functions and LangChain chains.

### Core components

#### 1) Streamlit UI + state management (`streamlit_app.py`)

- **Sidebar “Input” tab** chooses where content comes from:
  - **Custom Text**: a text area
  - **Upload PDF**: reads text from `PyPDF2.PdfReader`
  - **Web Search Link**: uses `utils.scrape_url(url)` to extract article text
- **Sidebar “Settings” tab** configures:
  - Explanation **style** (Beginner Friendly / Technical / Code_Oriented / Mathematical)
  - Explanation **length** (LinkedIn_post / Medium / Long)
  - Model temperature (re-instantiates `ChatOpenAI(...)` with the chosen temperature)
  - Toggles for concept extraction and audio output
- **Session state** (`st.session_state`) stores:
  - `current_summary` (latest summary)
  - `summaries` (history)
  - `key_concepts` (latest extracted concepts)
  - `messages` (chat transcript; a “system” message is used as summary context)
  - ratings/feedback fields for regeneration

Streamlit reruns your script top-to-bottom on user interactions; the session state objects are how the app “remembers” prior summaries, chat, and settings across reruns.

#### 2) Prompt template (`template.json`)

`template.json` is a serialized LangChain prompt definition. The app loads it with:

- `template = load_prompt("template.json")`
- `chain = template | model`

Then it invokes the chain with:

- `paper_input`: the content (or title) to summarize
- `style_input`: selected style
- `length_input`: selected length

This produces the summary text shown in the UI.

#### 3) Summary generation pipeline (main app: `streamlit_app.py`)

The main summarization path is:

- Load prompt: `template = load_prompt("template.json")`
- Compose: `chain = template | model`
- Invoke: `chain.invoke({paper_input, style_input, length_input})`

The result is a LangChain message; the app uses `result.content` as the final summary text and stores it in `st.session_state.current_summary` (and appends a record to `st.session_state.summaries`).

> Note: `demo.py` contains a more elaborate “regenerate with feedback” helper (`generate_summary(...)`) that uses `StrOutputParser()` to force a plain-string output. The main app currently summarizes directly from `template.json`.

#### 4) Key concept extraction (`extract_key_concepts` in `streamlit_app.py`)

Key concept extraction is LLM-driven and implemented as:

- `PromptTemplate(...) | model | StrOutputParser()`
- The prompt requests a JSON list of `{ "concept": ..., "description": ... }`
- The app does a best-effort `json.loads(...)` and returns `[]` on failure (with a UI error message)

#### 5) Visualization data generation (`generate_visualization_data` in `streamlit_app.py`)

If enabled, the app asks the LLM to return visualization data as JSON:

- `{"type": "bar"|"pie"|"line", "data": [{"label": "...", "value": 1-10}, ...]}`

The UI then renders the chart using `pandas` + `matplotlib`.

#### 6) Web scraping (`utils.py`)

`scrape_url(url)`:

- fetches the page HTML via `trafilatura.fetch_url(url)`
- extracts the main readable text via `trafilatura.extract(html)`
- returns either extracted text or an `"Error: ..."` string

This keeps the Streamlit UI logic simple: it can treat the scraper output as “content to summarize” if it doesn’t begin with `"Error"`.

#### 7) Text-to-speech (`utils.py`)

`text_to_audio_stream(text)`:

- uses `gTTS(text=..., lang=...)`
- writes MP3 bytes into an in-memory `io.BytesIO`
- Streamlit plays it via `st.audio(audio_stream, format="audio/mp3")`

This avoids writing audio files to disk and works well with Streamlit’s media APIs.

### End-to-end flow

1. **Startup**
   - `.env` is loaded
   - `OPENAI_API_KEY` is validated (the app fails fast if missing)
   - `ChatOpenAI` is instantiated
   - Streamlit page config + CSS is applied
2. **User provides input**
   - Custom text / PDF text extraction / URL scraping
3. **User clicks “Generate Summary”**
   - The prompt template is invoked with `{paper_input, style_input, length_input}`
   - `current_summary` is stored in `st.session_state`
   - A summary record is appended to `summaries`
4. **Optional post-processing**
   - Key concept extraction runs and stores `key_concepts`
   - Audio can be generated for the summary (and later for chat responses)
5. **Chat**
   - A “system” message holds the summary context
   - User questions are appended and passed into the LLM for contextual responses

## Operational notes

- **Ports**: Streamlit defaults to `8501`. You can override with `--server.port`.
- **Performance**: Streamlit suggests installing `watchdog` for faster reloads on macOS (`pip install watchdog`).
- **Secrets**: `.env` is already in `.gitignore` — never commit it.
- **Export feature**: the Export tab in the sidebar is a UI placeholder; actual file generation / `st.download_button` is not yet wired up.
- **Deprecated API**: `st.experimental_rerun()` is used in a couple places — upgrade to `st.rerun()` if you're on Streamlit ≥ 1.27.

## Troubleshooting

- **`OpenAI API key is missing`**
  - Ensure `.env` exists in the project root (same directory as `streamlit_app.py`) and contains `OPENAI_API_KEY=...`
  - Or export `OPENAI_API_KEY` in your shell before running Streamlit
- **URL scrape returns “Error: ...”**
  - The target site may block scraping, require JS rendering, or have an unsupported structure for `trafilatura`
- **Audio generation fails**
  - `gTTS` requires network access; verify you’re online

