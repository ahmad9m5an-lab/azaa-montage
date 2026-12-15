import subprocess
import sys
import os
import webbrowser

if __name__ == "__main__":
    base_dir = getattr(sys, '_MEIPASS', os.path.dirname(os.path.abspath(__file__)))
    app_path = os.path.join(base_dir, "app.py")
    
    webbrowser.open("http://localhost:8501")
    
    subprocess.run([
        sys.executable, "-m", "streamlit", "run", app_path,
        "--server.headless=true",
        "--server.maxUploadSize=4000"
    ])
