"""Run the DamagaAugumentAI web app:  python app.py   ->  http://127.0.0.1:5000"""
import os
from autoassess import create_app

app = create_app()

if __name__ == "__main__":
    # Debug mode is OFF unless explicitly requested (it would expose stack traces).
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=os.environ.get("AUTOASSESS_DEBUG") == "1")
