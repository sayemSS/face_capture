import cv2
import numpy as np
import base64
import os
import threading
import time
import asyncio
from datetime import datetime
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, FileResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="Face Capture API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

SAVE_DIR = "captured_photos"
os.makedirs(SAVE_DIR, exist_ok=True)

# Only one camera session allowed at a time
_camera_lock = threading.Lock()

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


class CaptureRequest(BaseModel):
    session_id: str           # Session/jesson number sent from external system
    phone_number: str         # Phone number sent from external system
    timeout: int = 60         # How many seconds to wait before timeout
    save_photo: bool = True   # Whether to save the photo to disk


def face_in_circle(fx, fy, fw, fh, cx, cy, r) -> bool:
    """Check whether the detected face center is inside the guide circle."""
    face_cx = fx + fw // 2
    face_cy = fy + fh // 2
    dist = np.hypot(face_cx - cx, face_cy - cy)
    return (dist < r * 0.38
            and fw > r * 0.50
            and fw < r * 1.70)


def run_camera_capture(session_id: str, phone_number: str, timeout: int):
    """
    Opens a camera window with a face-guide circle overlay.

    Behavior:
      - Circle turns green when the face is properly aligned.
      - User presses SPACE to capture the photo.
      - User presses Q or ESC to cancel.
      - Automatically exits after `timeout` seconds.

    Returns:
      Raw JPEG bytes if captured successfully, otherwise None.
    """
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Cannot open camera. Make sure the device is connected.")

    # Request 1280x720; use whatever resolution the camera actually provides
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)

    real_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    real_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Guide circle: centered, radius = 1/3 of the shorter side
    cx, cy = real_w // 2, real_h // 2
    r = min(real_h, real_w) // 3

    start = time.time()
    result_bytes = None

    WIN = f"Face Capture  |  Session: {session_id}  |  SPACE=Capture  Q=Cancel"

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Flip horizontally for a natural selfie/mirror view
        frame = cv2.flip(frame, 1)

        # --- Face detection ---
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # CLAHE improves detection under uneven lighting
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray_eq = clahe.apply(gray)
        faces = face_cascade.detectMultiScale(
            gray_eq,
            scaleFactor=1.08,
            minNeighbors=6,
            minSize=(int(r * 0.50), int(r * 0.50)),
            maxSize=(int(r * 1.80), int(r * 1.80)),
        )

        # Check if any detected face is properly inside the circle
        aligned = any(
            face_in_circle(fx, fy, fw, fh, cx, cy, r)
            for (fx, fy, fw, fh) in faces
        )

        # --- Build display frame ---
        display = frame.copy()

        # Darken the area outside the guide circle
        mask = np.zeros((real_h, real_w), dtype=np.uint8)
        cv2.circle(mask, (cx, cy), r, 255, -1)
        dark = (display * 0.35).astype(np.uint8)
        display = np.where(mask[:, :, np.newaxis] == 255, display, dark)

        # Circle color: green when aligned, blue when not
        c_col = (40, 220, 40) if aligned else (60, 110, 255)
        cv2.circle(display, (cx, cy), r, c_col, 3)

        # Decorative corner brackets around the circle
        blen = 38
        for dx, dy, a1, a2 in [(-1, -1, 180, 270), (1, -1, 270, 360),
                                 (-1,  1,  90, 180), (1,  1,   0,  90)]:
            cv2.ellipse(display, (cx + dx * r, cy + dy * r),
                        (blen, blen), 0, a1, a2, c_col, 4)

        # --- Bottom info bar ---
        bar = np.zeros((72, real_w, 3), dtype=np.uint8)
        bar[:] = (18, 18, 28)

        # Show session and phone number
        cv2.putText(bar, f"Session: {session_id}   |   Phone: {phone_number}",
                    (20, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (130, 130, 170), 1)

        # Status message
        if aligned:
            status_txt = "Face aligned!   Press  SPACE  to capture"
            s_col = (40, 220, 40)
        else:
            status_txt = "Move your face inside the circle"
            s_col = (80, 140, 255)

        cv2.putText(bar, status_txt, (20, 54),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.78, s_col, 2)

        # Timeout countdown
        remaining = max(0, int(timeout - (time.time() - start)))
        cv2.putText(bar, f"{remaining}s", (real_w - 80, 54),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.70, (90, 90, 110), 1)

        cv2.imshow(WIN, np.vstack([display, bar]))

        # --- Key handling ---
        key = cv2.waitKey(1) & 0xFF

        if key == ord(" ") and aligned:
            # Capture the clean frame (no overlay) when SPACE is pressed
            clean = frame.copy()

            # --- Crop the circle area and resize to 300x300 ---
            # Bounding box of the guide circle (clipped to frame edges)
            x1 = max(cx - r, 0)
            y1 = max(cy - r, 0)
            x2 = min(cx + r, real_w)
            y2 = min(cy + r, real_h)

            cropped = clean[y1:y2, x1:x2]                          # Square crop around circle
            output  = cv2.resize(cropped, (300, 300),               # Resize to exactly 300x300
                                 interpolation=cv2.INTER_LANCZOS4)  # Lanczos = sharpest resize

            # JPEG encode: quality 95, 4:4:4 chroma sampling (no color loss)
            ok, buf = cv2.imencode(
                ".jpg", output,
                [cv2.IMWRITE_JPEG_QUALITY, 95,
                 cv2.IMWRITE_JPEG_SAMPLING_FACTOR,
                 cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444]
            )
            if ok:
                result_bytes = buf.tobytes()

            # Brief white flash to confirm capture
            flash = np.ones_like(display) * 245
            cv2.imshow(WIN, flash)
            cv2.waitKey(130)
            break

        elif key in (ord("q"), 27):  # Q or ESC: cancel
            break

        elif (time.time() - start) >= timeout:
            break

    cap.release()
    cv2.destroyAllWindows()
    cv2.waitKey(1)  # Ensures the window closes properly on Windows

    return result_bytes


# ── API Endpoint ──────────────────────────────────────────────────
@app.post("/capture_face")
async def capture_face(req: CaptureRequest):
    """
    POST /capture_face

    Request body:
        session_id   : string  (required) - session/jesson number from external system
        phone_number : string  (required) - user phone number from external system
        timeout      : int     (optional, default=60)
        save_photo   : bool    (optional, default=true)

    Returns:
        session_id, phone_number, photo_bytes (base64 JPEG), timestamp, saved_path
    """
    # Prevent concurrent camera access
    if not _camera_lock.acquire(blocking=False):
        raise HTTPException(
            status_code=409,
            detail="Camera is already in use. Please wait and try again."
        )

    try:
        # Run the blocking camera function in a thread so FastAPI event loop is not blocked
        loop = asyncio.get_event_loop()
        jpeg_bytes = await loop.run_in_executor(
            None,
            lambda: run_camera_capture(
                session_id=req.session_id,
                phone_number=req.phone_number,
                timeout=req.timeout,
            )
        )
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        _camera_lock.release()

    if jpeg_bytes is None:
        raise HTTPException(
            status_code=408,
            detail="Photo not captured. Session timed out or user cancelled."
        )

    photo_b64 = base64.b64encode(jpeg_bytes).decode("utf-8")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Optionally save to disk for auditing
    saved_path = None
    if req.save_photo:
        fname = f"{SAVE_DIR}/{req.session_id}_{req.phone_number}_{timestamp}.jpg"
        with open(fname, "wb") as f:
            f.write(jpeg_bytes)
        saved_path = fname

    return JSONResponse({
        "success": True,
        "session_id": req.session_id,
        "phone_number": req.phone_number,
        "timestamp": timestamp,
        "photo_bytes": photo_b64,           # Base64-encoded JPEG bytes
        "photo_size_bytes": len(jpeg_bytes),
        "saved_path": saved_path,
        # Direct URL to view the photo in browser (only works if save_photo=true)
        "photo_url": f"http://localhost:8000/photo/{req.session_id}",
        "all_photos_url": "http://localhost:8000/photos",
    })


@app.get("/health")
def health():
    return {"status": "ok", "time": datetime.now().isoformat()}


@app.get("/")
def root():
    return {
        "api": "Face Capture API v2.0",
        "endpoint": "POST /capture_face",
        "body_schema": {
            "session_id": "string (required)",
            "phone_number": "string (required)",
            "timeout": "int (optional, default=60)",
            "save_photo": "bool (optional, default=true)",
        },
        "controls": "SPACE = capture  |  Q / ESC = cancel",
    }


# ── Photo viewer endpoints ────────────────────────────────────────

@app.get("/photo/{session_id}", response_class=FileResponse)
def view_photo(session_id: str):
    """
    GET /photo/{session_id}

    Returns the captured JPEG image directly — viewable in any browser.
    Looks for the most recent file matching the session_id in captured_photos/.

    Example: http://localhost:8000/photo/SES-001
    """
    # Find the most recent file for this session_id
    matches = [
        f for f in os.listdir(SAVE_DIR)
        if f.startswith(session_id + "_") and f.endswith(".jpg")
    ]
    if not matches:
        raise HTTPException(
            status_code=404,
            detail=f"No photo found for session_id '{session_id}'. "
                   "Make sure save_photo=true was set during capture."
        )

    # Sort by filename (timestamp is embedded) → pick the latest
    matches.sort(reverse=True)
    filepath = os.path.join(SAVE_DIR, matches[0])

    return FileResponse(
        path=filepath,
        media_type="image/jpeg",
        filename=matches[0],
    )


@app.get("/photos", response_class=HTMLResponse)
def list_photos(request_host: str = "localhost:8000"):
    """
    GET /photos

    Returns a simple HTML page listing all captured photos with preview thumbnails.
    Open in browser: http://localhost:8000/photos
    """
    files = sorted(
        [f for f in os.listdir(SAVE_DIR) if f.endswith(".jpg")],
        reverse=True,
    )

    if not files:
        return HTMLResponse("<h2>No photos captured yet.</h2>")

    cards = ""
    for fname in files:
        # Filename format: {session_id}_{phone}_{timestamp}.jpg
        parts = fname.replace(".jpg", "").split("_")
        session = parts[0] if parts else "—"
        cards += f"""
        <div style="background:#1a1d2e;border:1px solid #2d3561;border-radius:12px;
                    padding:12px;margin:10px 0;display:flex;align-items:center;gap:16px;">
            <img src="/photo/{session}" width="120" height="90"
                 style="border-radius:8px;object-fit:cover;border:2px solid #2d3561;">
            <div>
                <div style="color:#4facfe;font-weight:700;font-size:1rem;">{fname}</div>
                <div style="margin-top:6px;">
                    <a href="/photo/{session}" target="_blank"
                       style="background:#4facfe;color:#000;padding:5px 14px;
                              border-radius:6px;text-decoration:none;font-weight:600;
                              font-size:0.85rem;">
                        View Full Photo
                    </a>
                </div>
            </div>
        </div>"""

    html = f"""
    <!DOCTYPE html><html>
    <head>
        <title>Captured Photos</title>
        <style>
            body {{ background:#0f1117; color:#e5e7eb;
                   font-family:Inter,sans-serif; padding:2rem; }}
            h2 {{ color:#4facfe; }}
        </style>
    </head>
    <body>
        <h2>Captured Photos ({len(files)} total)</h2>
        {cards}
    </body>
    </html>"""

    return HTMLResponse(html)