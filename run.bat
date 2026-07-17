@echo off
REM Quick start for Windows
if not exist .venv (
  python -m venv .venv
)
call .venv\Scripts\activate.bat
pip install -r requirements.txt
python scripts\setup_dirs.py
if not exist .env (
  copy .env.example .env
  echo Created .env — add your OPENAI_API_KEY or GEMINI_API_KEY
)
echo.
echo Starting Streamlit...
streamlit run streamlit_app.py
