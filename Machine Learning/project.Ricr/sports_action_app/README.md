# Sports Action Image Classification (Full-Stack App)

Full Flask backend + HTML/CSS/JS frontend for the **Sports Action Image Classification (CNN)** notebook (`Running`, `Riding Bike`, `Riding Horse`).

## Project Structure

- `app.py` — Flask REST API (`/`, `/api/status`, `/api/download-data`, `/api/train`, `/api/metrics`, `/api/sample-image`, `/api/predict`)
- `model_cnn.py` — PyTorch `Net` (4-block CNN) + optional `ResNet-18` transfer learning, Windows-safe dataset downloader, balanced split, OneCycleLR training, evaluation metrics, checkpoint persistence (`artifacts/sports_cnn.pt`), and image inference
- `templates/index.html` — Dashboard UI
- `static/style.css` — Responsive styling
- `static/script.js` — Frontend interactions, SVG training curves, confusion matrix, test gallery, and drag-and-drop prediction
- `requirements.txt` — Python dependencies

## Setup & Run

```powershell
cd "Machine Learning\project.Ricr\sports_action_app"
pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5000` in your browser, click **Download Dataset** (or click **Train & Evaluate** directly), and once trained, upload any image to classify it.
