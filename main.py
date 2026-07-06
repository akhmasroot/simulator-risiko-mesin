import streamlit as st
import joblib
import numpy as np
import pandas as pd

# Konfigurasi Halaman
st.set_page_config(page_title="Prediksi Risiko Mesin", layout="centered")

# Load Model dan Scaler
@st.cache_resource
def load_assets():
    model = joblib.load('model_risiko_v1.joblib')
    scaler = joblib.load('scaler_risiko_v1.joblib')
    return model, scaler

try:
    model, scaler = load_assets()
except Exception as e:
    st.error(f"Gagal memuat model atau scaler: {e}")
    st.stop()

# Header
st.title("🛠️ Sistem Pemantauan Risiko Mesin")
st.write("Masukkan parameter sensor mesin untuk melihat estimasi skor risiko.")

# Input Data
with st.container():
    col1, col2 = st.columns(2)
    with col1:
        suhu = st.number_input("Suhu Mesin (°C)", min_value=0.0, max_value=300.0, value=80.0, step=0.5)
    with col2:
        getaran = st.number_input("Getaran Mesin (mm/s)", min_value=0.0, max_value=100.0, value=6.0, step=0.1)

# Tombol Prediksi
if st.button("Prediksi Risiko"):
    # Preprocessing
    input_data = np.array([[suhu, getaran]])
    input_scaled = scaler.transform(input_data)
    
    # Prediksi
    skor_risiko = model.predict(input_scaled)[0]
    
    # Tampilan Hasil
    st.divider()
    st.subheader("Hasil Analisis:")
    
    # Menentukan warna status
    if skor_risiko < 40:
        st.success(f"Skor Risiko: {skor_risiko:.2f} (Aman)")
    elif skor_risiko < 75:
        st.warning(f"Skor Risiko: {skor_risiko:.2f} (Waspada)")
    else:
        st.error(f"Skor Risiko: {skor_risiko:.2f} (Bahaya!)")
    
    # Deteksi Drift (Sederhana berdasarkan data latihan)
    # Rata-rata referensi: Suhu=80, Getaran=6
    train_mean_ref = np.array([80.0, 6.0])
    drift = np.abs(input_data[0] - train_mean_ref)
    threshold = 20.0 # Threshold disesuaikan untuk demo
    
    if np.any(drift > threshold):
        st.info("💡 **Catatan:** Input berada di luar jangkauan data normal. Hasil mungkin kurang akurat.")

# Footer
st.markdown("---")
st.caption("Aplikasi Prediksi Risiko v1.0 - Berbasis Linear Regression")
