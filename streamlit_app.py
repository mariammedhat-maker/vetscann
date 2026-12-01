"""Quick test UI.  Run:  streamlit run app_streamlit.py   (uses the same infer.py as the API)"""
import base64, io
import streamlit as st
from PIL import Image
from infer import Predictor

st.set_page_config(page_title="Fracture X-ray AI", layout="wide")
st.title("Fracture X-ray AI")
st.caption("AI-assisted screening. A veterinarian must review every image.")

@st.cache_resource
def load(): return Predictor()

f = st.file_uploader("Upload an X-ray", type=["png", "jpg", "jpeg", "webp"])
if f:
    img = Image.open(f)
    r = load().predict(img)
    c1, c2 = st.columns(2)
    c1.image(img, caption="Original", use_container_width=True)
    c2.image(Image.open(io.BytesIO(base64.b64decode(r["heatmap"].split(",")[1]))),
             caption="Grad-CAM (where the model looked)", use_container_width=True)
    (st.error if r["label"] == "Fracture" else st.success)(f"{r['label'].upper()} - confidence {r['confidence']}%")
    st.write(f"P(fracture) = {r['p_fracture']} | model: {r['model']}")
