@echo off
echo ========================================
echo    RAG Corrector - Starting Backend
echo ========================================

cd /d D:\rag-corrector

echo Activating virtual environment...
call .\venv\Scripts\activate

echo Starting server...
start "RAG Backend" python -m uvicorn app.main:app --host 127.0.0.1 --port 8000

echo Backend starting on http://127.0.0.1:8000
echo Docs: http://127.0.0.1:8000/docs
echo Wait ~2 minutes for models to load...
pause