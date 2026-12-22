# FlightWise AI

FlightWise AI is a conversation-first, tool-using AI travel assistant built with Python and Streamlit, following the UI/UX Pro Max design system (`design-system/flightwise-ai/MASTER.md`).

## Features

- **Autonomous Tool-Calling Travel Agent**: Uses native JSON-schema tool calling (`lookup_airports`, `search_flights`, `rank_and_compare_flights`, `inspect_current_offers`) with multi-turn memory and anti-hallucination guardrails.
- **Live DRCT Flight Offers**: Queries `https://sandbox-api.drct.aero/offers_search` for real itineraries, durations, layovers, fare/tax breakdowns, and baggage allowances.
- **Zero-Cost Dual Runtime**:
  - **Local**: Runs natively with local Ollama (`gemma4:e2b`).
  - **Cloud (Streamlit Community Cloud)**: Works immediately in honest **Rule-Based Fallback** mode using only `DRCT_API_KEY`, or upgrades automatically to full autonomous LLM tool calling if you add an optional free-tier `GEMINI_API_KEY` (Google AI Studio) or `GROQ_API_KEY` in Streamlit Secrets.

## Local Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Create a local `.env` file (never commit it):
   ```env
   DRCT_API_KEY=your_drct_sandbox_api_key_here
   ```
3. Run the Streamlit app:
   ```bash
   streamlit run streamlit_app.py
   ```
4. Run automated tests:
   ```bash
   python3 -m unittest discover -s . -p "test_*.py" -v
   ```

## Deploying to Streamlit Community Cloud

1. Push this repository to GitHub (ensure `.env` is ignored by `.gitignore`).
2. Go to [share.streamlit.io](https://share.streamlit.io), select your repository, branch `main`, and main file `streamlit_app.py`.
3. Under **App Settings → Secrets**, add your secrets using `.streamlit/secrets.toml.example` as a template:
   ```toml
   DRCT_API_KEY = "your_drct_sandbox_api_key_here"
   # Optional free cloud LLM key for full autonomous tool calling in the cloud:
   # GEMINI_API_KEY = "your_free_gemini_api_key_here"
   ```
