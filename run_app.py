import sys
import os
import webbrowser
import threading
import time
import multiprocessing
from streamlit.web import cli as stcli

def open_browser():
    time.sleep(2.5)
    webbrowser.open("http://localhost:8501")

if __name__ == "__main__":
    multiprocessing.freeze_support()
    
    base_dir = getattr(sys, '_MEIPASS', os.path.dirname(os.path.abspath(__file__)))
    app_path = os.path.join(base_dir, "app.py")
    
    threading.Thread(target=open_browser, daemon=True).start()
    
    sys.argv = [
        "streamlit",
        "run",
        app_path,
        "--global.developmentMode=false",
        "--server.headless=true",
        "--server.port=8501",
        "--server.maxUploadSize=4000"
    ]
    sys.exit(stcli.main())
