# 📷 Face Capture API + Streamlit UI

## Project Structure

```
face_capture/
├── api.py              ← FastAPI backend
├── streamlit_app.py    ← Streamlit UI tester
├── requirements.txt    ← Dependencies
└── captured_photos/    ← Auto-created, stores captured images
```

## ⚙️ Setup

```bash
pip install -r requirements.txt
```

##  Run

### Step 1 — Start the API (Terminal 1)
```bash
uvicorn api:app --reload --port 8000
```
API will be live at: http://localhost:8000

### Step 2 — Start Streamlit UI (Terminal 2)
```bash
streamlit run streamlit_app.py
```
UI will open at: http://localhost:8501

## 🔗 API Usage

### Direct cURL
```bash
curl -X POST "http://localhost:8000/capture_face?timeout=30&save=true"
```

### Python
```python
import requests, base64
from PIL import Image
import io

res = requests.post("http://localhost:8000/capture_face")
data = res.json()

print("Unique Number:", data["number"])
img = Image.open(io.BytesIO(base64.b64decode(data["photo"])))
img.save("my_face.jpg")
```

## 📤 Response
```json
{
    "success": true,
    "number": "3847562910",
    "timestamp": "20250314_153022",
    "photo": "<base64_jpeg_string>",
    "saved_path": "captured_photos/face_3847562910_20250314_153022.jpg"
}
```

## 💡 Notes
- Camera must be connected and accessible
- Works on Windows, Mac, Linux
- Press **Q** on the camera window to cancel
- Align face inside the green circle and hold still for 1.5 seconds to auto-capture
