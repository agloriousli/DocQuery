"""Entry point: run API or Streamlit."""
import sys

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "streamlit":
        import subprocess
        subprocess.run(["streamlit", "run", "streamlit_app.py", "--server.port", "8501"], check=True)
    else:
        import uvicorn
        uvicorn.run("app.api:app", host="0.0.0.0", port=8000, reload=True)
