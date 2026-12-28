import json
import sqlite3

import streamlit as st
from dotenv import load_dotenv
from PIL import Image, ImageOps

from agrovision.advisor import advise
from agrovision.router import diagnose

load_dotenv()
st.set_page_config(page_title="AgroVision AI", page_icon="🌿")
st.title("🌿 AgroVision AI")
st.caption("An image-based prediction is not a substitute for professional diagnosis.")

with st.sidebar:
    region = st.text_input("Region")
    stage = st.text_input("Crop growth stage (optional)")
    symptoms = st.text_area("Symptoms you see (optional)")
    consent = st.checkbox("Save this diagnosis to history on this server")

upload = st.file_uploader("Upload a leaf photo", type=["jpg", "jpeg", "png"])
camera = st.camera_input("Or take a photo") if st.toggle("Use camera") else None
source = camera or upload

if source and st.button("Analyse", type="primary"):
    try:
        image = ImageOps.exif_transpose(Image.open(source)).convert("RGB")
    except Exception:
        st.error("This file is not a valid image.")
        st.stop()
    st.image(image, width=300)
    try:
        r = diagnose(image)
    except FileNotFoundError:
        st.error("Plant model not found. Train it first (see README).")
        st.stop()
    if "plant" in r:
        st.metric("Plant", r["plant"], f"{r['plant_confidence']:.0%} confidence", delta_color="off")
    if r["status"] not in ("healthy", "diseased"):
        st.warning(r["message"])
        st.stop()
    st.metric("Result", r["disease"], f"{r['confidence']:.0%} confidence", delta_color="off")
    for label, p in r["alternatives"]:
        st.write(f"Alternative: {label.split('___')[-1].replace('_', ' ')} ({p:.0%})")
    with st.spinner("Preparing advice..."):
        advice = advise(r["plant"], r["disease"], r["confidence"], r["status"] == "healthy",
                        region, stage, symptoms)
    for key, value in advice.items():
        if key not in ("references", "source"):
            st.subheader(key.replace("_", " ").title())
            st.write(value)
    st.write("Reference for approved plant protection:", *advice["references"])
    report = json.dumps({**r, "advice": advice}, indent=2)
    st.download_button("Download report", report, "diagnosis.json")
    if consent:
        with sqlite3.connect("history.db") as db:
            db.execute("CREATE TABLE IF NOT EXISTS history(date TEXT DEFAULT CURRENT_TIMESTAMP,"
                       "crop TEXT, disease TEXT, confidence REAL, advice TEXT)")
            db.execute("INSERT INTO history(crop,disease,confidence,advice) VALUES (?,?,?,?)",
                       (r["plant"], r["disease"], r["confidence"], json.dumps(advice)))
