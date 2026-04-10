
import streamlit as st
import joblib          # ← changed from pickle
import numpy as np

model = joblib.load('rf_model.pkl')       # ← changed
encoders = joblib.load('encoders.pkl')    # ← changed

# rest of the code stays exactly the same...
