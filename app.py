# app.py (FRONTEND)
import time
import numpy as np
import pandas as pd
import streamlit as st
import backend as be

st.title("Buku Peluang")

# 1. Menu
nama = st.selectbox("Pilih distribusi", list(be.D))
d = be.D[nama]

# 2. Form
q = {}
for k, v, lo, hi in d["p"]:
    q[k] = st.number_input(k, type(v)(lo), type(v)(hi), v, key=nama + k)
x = st.number_input("k" if d["diskrit"] else "x", value=d["x"], key=nama + "x")

# 3. Hitung
try:
    h = be.hitung(nama, q, x)
except ValueError as e:
    st.error(str(e))
    st.stop()

st.latex(d["rumus"])
for label, nilai in h["hasil"].items():
    st.write(label, "=", round(nilai, 5))

# 4. Diagram dan simulasi
X = h["X"]
s = X.rvs(2000, random_state=1)
lo, hi = X.ppf(0.001), X.ppf(0.999)

def tabel(n):
    if d["diskrit"]:
        t = np.arange(int(lo), int(hi) + 1)
        teori = X.pmf(t)
        sim = [(s[:n] == k).mean() for k in t]
    else:
        tepi = np.linspace(lo, hi, 31)
        t = (tepi[:-1] + tepi[1:]) / 2
        teori = X.pdf(t)
        sim = np.histogram(s[:n], tepi, density=True)[0]
    return pd.DataFrame({"teori": teori, "simulasi": sim}, index=t)

grafik = st.empty()
if st.button("Jalankan simulasi"):
    for n in range(100, 2000, 100):
        grafik.line_chart(tabel(n))
        time.sleep(0.1)
grafik.line_chart(tabel(2000))
st.write("Rata-rata simulasi:", round(s.mean(), 3), "| Teori:", round(h["mean"], 3))

# 5. Langkah penyelesaian
st.subheader("Langkah penyelesaian")
for i, (judul, rumus) in enumerate(h["langkah"], 1):
    st.write(f"{i}. {judul}")
    st.latex(rumus)

# 6. AI
if st.button("Buat rangkuman dan soal"):
    data = {"distribusi": nama, "parameter": q, "x": x, "hasil": h["hasil"],
            "mean": h["mean"], "variansi": h["var"], "rata_rata_simulasi": float(s.mean())}
    try:
        a = be.ai(data, st.secrets["GEMINI_API_KEY"])
        st.write(a["ringkasan"])
        for soal in a["soal"]:
            st.write(soal["pertanyaan"])
            with st.expander("Jawaban"):
                st.write(soal["jawaban"])
    except Exception as e:
        st.error(f"AI gagal: {e}")