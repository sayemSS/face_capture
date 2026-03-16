import streamlit as st
import requests
import base64
import json
from PIL import Image
import io

st.set_page_config(
    page_title="Face Capture API Tester",
    page_icon="📷",
    layout="centered",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.big-num {
    font-size: 2rem; font-weight: 700; color: #4facfe;
    letter-spacing: 4px; text-align: center;
    padding: 0.8rem 1rem;
    background: rgba(79,172,254,0.08);
    border-radius: 12px; border: 1px dashed rgba(79,172,254,0.35);
    margin: 0.5rem 0 1rem;
}
</style>
""", unsafe_allow_html=True)

# ── Session state ──────────────────────────────────────────────────
if "last" not in st.session_state:
    st.session_state.last = None

# ── Sidebar ────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### Settings")
    api_host = st.text_input("API Host", value="http://localhost:8000")
    timeout_val = st.slider("Camera Timeout (seconds)", 15, 120, 60)
    save_to_disk = st.checkbox("Save photo to disk", value=True)
    st.divider()
    st.markdown("### Run Commands")
    st.code("uvicorn api:app --reload --port 8000", language="bash")
    st.code("streamlit run streamlit_app.py", language="bash")

# ── Title ──────────────────────────────────────────────────────────
st.markdown("## Face Capture API — Test UI")
st.caption("External system sends session_id + phone_number → camera opens → press SPACE to capture")

st.divider()

# ── Inputs ─────────────────────────────────────────────────────────
col1, col2 = st.columns(2)
with col1:
    session_id = st.text_input(
        "Session ID",
        value="SES-001",
        help="Session number coming from the external system"
    )
with col2:
    phone_number = st.text_input(
        "Phone Number",
        value="01712345678",
        help="User phone number from the external system"
    )

st.divider()

# ── Capture button ─────────────────────────────────────────────────
st.info(
    "Click the button to hit the API. The camera will open. "
    "Align your face inside the circle, then press **SPACE** to capture.",
    icon="ℹ️"
)

if st.button("Hit API — Open Camera & Capture", use_container_width=True, type="primary"):
    if not session_id.strip() or not phone_number.strip():
        st.error("Please provide both Session ID and Phone Number.")
    else:
        payload = {
            "session_id": session_id.strip(),
            "phone_number": phone_number.strip(),
            "timeout": timeout_val,
            "save_photo": save_to_disk,
        }

        with st.spinner("Camera is running... Align your face and press SPACE..."):
            try:
                resp = requests.post(
                    f"{api_host}/capture_face",
                    json=payload,
                    timeout=timeout_val + 45,  # Extra buffer for camera close + processing
                )

                if resp.status_code == 200:
                    st.session_state.last = resp.json()
                    st.success("Photo captured successfully!")
                elif resp.status_code == 408:
                    st.error("Timeout — face was not detected or the session was cancelled.")
                elif resp.status_code == 409:
                    st.warning("Camera is busy with another request. Please try again shortly.")
                else:
                    detail = resp.json().get("detail", "Unknown error")
                    st.error(f"Error {resp.status_code}: {detail}")

            except requests.exceptions.ConnectionError:
                st.error(
                    f"Cannot connect to API at `{api_host}`. "
                    "Make sure `uvicorn api:app --reload --port 8000` is running."
                )
            except Exception as e:
                st.error(f"Unexpected error: {e}")

# ── Result ─────────────────────────────────────────────────────────
if st.session_state.last:
    d = st.session_state.last
    st.divider()
    st.markdown("### Result")

    # Show the returned session_id and phone_number
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Session ID (returned by API)**")
        st.markdown(f'<div class="big-num">{d["session_id"]}</div>', unsafe_allow_html=True)
    with c2:
        st.markdown("**Phone Number (returned by API)**")
        st.markdown(f'<div class="big-num">{d["phone_number"]}</div>', unsafe_allow_html=True)

    # Metadata row
    m1, m2, m3 = st.columns(3)
    m1.metric("Timestamp", d.get("timestamp", "—"))
    m2.metric("Photo Size", f"{d['photo_size_bytes'] / 1024:.1f} KB")
    m3.metric("Saved to Disk", "Yes" if d.get("saved_path") else "No")

    if d.get("saved_path"):
        st.caption(f"File path: `{d['saved_path']}`")

    st.divider()

    # Captured photo
    st.markdown("**Captured Photo**")
    img_bytes = base64.b64decode(d["photo_bytes"])
    img = Image.open(io.BytesIO(img_bytes))
    w, h = img.size
    st.image(img, caption=f"Session: {d['session_id']}  |  {w} x {h} px", use_container_width=True)

    # Download buttons
    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            "Download Photo (.jpg)",
            data=img_bytes,
            file_name=f"face_{d['session_id']}_{d['phone_number']}.jpg",
            mime="image/jpeg",
            use_container_width=True,
        )
    with dl2:
        # Exclude raw photo bytes from the JSON download for readability
        safe = {k: v for k, v in d.items() if k != "photo_bytes"}
        safe["photo_bytes"] = "(base64 string — omitted for readability)"
        st.download_button(
            "Download JSON",
            data=json.dumps(safe, indent=2, ensure_ascii=False),
            file_name=f"result_{d['session_id']}.json",
            mime="application/json",
            use_container_width=True,
        )

    # Raw JSON preview
    with st.expander("Raw API Response (JSON)"):
        preview = dict(d)
        preview["photo_bytes"] = d["photo_bytes"][:60] + "...[truncated]"
        st.code(json.dumps(preview, indent=2, ensure_ascii=False), language="json")

st.divider()
st.caption("Face Capture API v2.0  ·  FastAPI + OpenCV + Streamlit")