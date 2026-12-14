# StudyMate - Personal Study Planner & Note Retriever

## Requirements
- Python 3.10 to 3.12 recommended
- VS Code
- Internet connection for optional Gemini responses

## Setup in VS Code terminal (PowerShell)

1. Open this folder in VS Code.
2. Create a virtual environment:

   python -m venv .venv

3. Activate it:

   .venv\Scripts\Activate.ps1

   If PowerShell blocks activation, use Command Prompt terminal instead:

   .venv\Scripts\activate.bat

4. Install packages:

   python -m pip install --upgrade pip
   pip install -r requirements.txt

5. Start the website:

   python -m streamlit run app.py

6. Open the local URL shown in the terminal (usually http://localhost:8501).

## Optional Gemini API
The RAG retrieval works locally using TF-IDF. To enable Gemini-generated explanations grounded in retrieved note sections, set the GEMINI_API_KEY environment variable before starting Streamlit.

PowerShell (current terminal only):
$env:GEMINI_API_KEY="YOUR_API_KEY"

Command Prompt (current terminal only):
set GEMINI_API_KEY=YOUR_API_KEY

Then start the app in the same terminal.

Without the key, StudyMate still retrieves relevant passages from uploaded notes and displays them as evidence.

## Features
- Upload PDF, DOCX and TXT notes
- Text extraction and chunking
- TF-IDF retrieval (RAG retrieval stage)
- Optional Gemini generation using retrieved context
- Topic-based revision planner
- Session memory for goals, chat and progress
- Dark navy and purple Streamlit interface

## Important notes
- Session memory lasts while the Streamlit session remains active. It is not permanent database storage.
- Scanned/image-only PDFs may require OCR before text can be extracted.
- TF-IDF is a lightweight local retrieval method suitable for a college prototype; it is not a neural embedding model.
