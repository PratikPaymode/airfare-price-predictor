import streamlit as st
import joblib
import numpy as np
import os

st.write("App started...")  # debug line

try:
    model = joblib.load('rf_model.pkl')
    st.write("Model loaded ✅")
except Exception as e:
    st.error(f"Model error: {e}")
    st.stop()

try:
    encoders = joblib.load('encoders.pkl')
    st.write("Encoders loaded ✅")
    st.write(f"Encoder keys: {list(encoders.keys())}")
except Exception as e:
    st.error(f"Encoder error: {e}")
    st.stop()
