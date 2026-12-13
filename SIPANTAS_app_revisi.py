import streamlit as st
from datetime import datetime
import pandas as pd
import altair as alt

# ============================================================
# SIPANTAS - Sistem Pakar Diagnosa Tanaman
# Forward Chaining + Teorema Bayes + Expected Utility
# Parameter probabilitas dan utilitas adalah asumsi simulasi.
# Validasi ahli dan data lapangan diperlukan sebelum penggunaan nyata.
# ============================================================

st.set_page_config(
    page_title="SIPANTAS | Smart Plant Assistant",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -------------------- THEME / CSS --------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@600;700&display=swap');

:root {
  --forest: #173f32;
  --leaf: #2e7654;
  --mint: #eaf4ed;
  --cream: #f7faf6;
  --ink: #20352b;
  --muted: #718078;
}
.stApp { background: var(--cream); color: var(--ink); }
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.block-container { padding-top: 1.8rem; padding-bottom: 3rem; max-width: 1180px; }
h1, h2, h3 { color: var(--forest); }
.hero {
  background: linear-gradient(120deg, #173f32 0%, #2e7654 62%, #78a987 100%);
  padding: 2rem 2.2rem; border-radius: 24px; color: white; margin-bottom: 1.2rem;
  box-shadow: 0 12px 30px rgba(23,63,50,.12);
}
.hero h1 { color: white; font-family: 'Playfair Display', serif; font-size: 2.45rem; margin: 0; }
.hero p { color: #e3f1e7; margin: .4rem 0 0 0; font-size: 1rem; }
.eyebrow { text-transform: uppercase; letter-spacing: .14em; font-size: .72rem; color: #c5e5cf; font-weight: 700; }
.panel {
  background: white; border: 1px solid #e3ece5; border-radius: 18px;
  padding: 1.1rem 1.25rem; box-shadow: 0 4px 18px rgba(23,63,50,.045);
}
.chat-user {
  background: #e5f2e9; border: 1px solid #d2e7d8; padding: .85rem 1rem;
  border-radius: 16px 16px 4px 16px; margin: .5rem 0 .8rem auto; max-width: 85%;
}
.chat-bot {
  background: white; border: 1px solid #e5ece6; padding: .9rem 1rem;
  border-radius: 16px 16px 16px 4px; margin: .5rem auto .8rem 0; max-width: 92%;
}
.small-muted { color: #718078; font-size: .86rem; }
div[data-testid="stMetric"] {
  background: white; border: 1px solid #e3ece5; border-radius: 16px; padding: 14px 16px;
}
.stButton > button[kind="primary"] {
  background: #246847; border: 0; border-radius: 12px; color: white; font-weight: 700;
}
.stButton > button { border-radius: 11px; }
section[data-testid="stSidebar"] { background: #edf5ef; }
hr { border-color: #e3ece5; }
</style>
""", unsafe_allow_html=True)

# -------------------- AI LOGIC --------------------
RULES = [
    ("R1", {"bercak_coklat", "lembap_tinggi"}, "jamur"),
    ("R2", {"daun_kuning", "lembap_rendah"}, "kurang_air"),
    ("R3", {"jamur"}, "saran_fungisida"),
    ("R4", {"kurang_air"}, "saran_siram"),
]

PRIOR_JAMUR = 0.30
LIKELIHOOD = {
    "bercak_coklat": {
        "jamur": {"ya": 0.80, "tidak": 0.20},
        "bukan_jamur": {"ya": 0.20, "tidak": 0.80},
    },
    "daun_kuning": {
        "jamur": {"ya": 0.40, "tidak": 0.60},
        "bukan_jamur": {"ya": 0.50, "tidak": 0.50},
    },
    "lembap_tinggi": {
        "jamur": {"ya": 0.70, "tidak": 0.30},
        "bukan_jamur": {"ya": 0.30, "tidak": 0.70},
    },
}

UTILITAS = {
    ("semprot", "sakit"): 80,
    ("semprot", "sehat"): -20,
    ("tidak", "sakit"): -100,
    ("tidak", "sehat"): 0,
}

def forward_chaining(fakta_awal):
    fakta = set(fakta_awal)
    jejak = []
    changed = True
    while changed:
        changed = False
        for nama, syarat, hasil in RULES:
            if syarat.issubset(fakta) and hasil not in fakta:
                fakta.add(hasil)
                jejak.append({"aturan": nama, "syarat": sorted(syarat), "hasil": hasil})
                changed = True
    return fakta, jejak

def bayes_naif(bukti):
    p_e_jamur = PRIOR_JAMUR
    p_e_bukan = 1 - PRIOR_JAMUR
    for key, answer in bukti.items():
        p_e_jamur *= LIKELIHOOD[key]["jamur"][answer]
        p_e_bukan *= LIKELIHOOD[key]["bukan_jamur"][answer]
    denominator = p_e_jamur + p_e_bukan
    return p_e_jamur / denominator if denominator else 0.0

def expected_utility(aksi, p_sakit):
    return (
        p_sakit * UTILITAS[(aksi, "sakit")]
        + (1 - p_sakit) * UTILITAS[(aksi, "sehat")]
    )

def analyze(kelembapan, bercak, kuning):
    fakta_awal = {
        "bercak_coklat" if bercak == "ya" else "tidak_bercak_coklat",
        "daun_kuning" if kuning == "ya" else "tidak_daun_kuning",
        "lembap_tinggi" if kelembapan >= 60 else "lembap_rendah",
    }
    fakta, trace = forward_chaining(fakta_awal)
    result = {
        "fakta_awal": sorted(fakta_awal),
        "fakta_akhir": sorted(fakta),
        "trace": trace,
        "diagnosis": [],
        "probability": None,
        "eu_semprot": None,
        "eu_tidak": None,
        "decision": None,
        "kelembapan": kelembapan,
        "bercak": bercak,
        "kuning": kuning,
    }
    if "jamur" in fakta:
        result["diagnosis"].append("Indikasi penyakit jamur")
        evidence = {
            "bercak_coklat": bercak,
            "daun_kuning": kuning,
            "lembap_tinggi": "ya" if kelembapan >= 60 else "tidak",
        }
        p = bayes_naif(evidence)
        eu_s = expected_utility("semprot", p)
        eu_t = expected_utility("tidak", p)
        result.update({
            "probability": p,
            "eu_semprot": eu_s,
            "eu_tidak": eu_t,
            "decision": "Semprot" if eu_s > eu_t else ("Tidak semprot" if eu_t > eu_s else "Imbang"),
        })
    if "kurang_air" in fakta:
        result["diagnosis"].append("Indikasi kekurangan air")
    return result

# -------------------- SESSION STATE --------------------
if "messages" not in st.session_state:
    st.session_state.messages = [{
        "role": "assistant",
        "content": "Halo! Saya SIPANTAS 🌱. Saya akan membantu memeriksa kondisi tanaman berdasarkan kelembapan dan gejala daun. Pilih menu **Mulai pemeriksaan** untuk memulai."
    }]
if "history" not in st.session_state:
    st.session_state.history = []
if "latest_result" not in st.session_state:
    st.session_state.latest_result = None

# -------------------- SIDEBAR --------------------
with st.sidebar:
    st.markdown("## 🌿 SIPANTAS")
    st.caption("Smart Plant Assistant")
    page = st.radio(
        "Navigasi",
        ["Chat Diagnosa", "Hasil Analisis", "Riwayat Diagnosa", "Tentang SIPANTAS"],
        label_visibility="collapsed",
    )
    st.divider()
    st.markdown("**Metode AI**")
    st.caption("• Forward Chaining\n\n• Teorema Bayes\n\n• Expected Utility")
    st.divider()
    st.caption("Prototipe pembelajaran — bukan alat diagnosis pertanian tervalidasi.")

# -------------------- HEADER --------------------
st.markdown("""
<div class="hero">
  <div class="eyebrow">SMART PLANT ASSISTANT</div>
  <h1>Rawat tanaman dengan keputusan yang lebih terarah.</h1>
  <p>Asisten pemeriksaan tanaman berbasis sistem pakar dan penalaran probabilistik.</p>
</div>
""", unsafe_allow_html=True)

# -------------------- PAGE: CHAT --------------------
if page == "Chat Diagnosa":
    st.subheader("💬 Chat diagnosa")
    st.markdown('<div class="small-muted">Masukkan kondisi tanaman. SIPANTAS akan menampilkan fakta, aturan yang aktif, dan hasil analisis.</div>', unsafe_allow_html=True)

    for msg in st.session_state.messages:
        # Gunakan komponen chat Streamlit agar format Markdown seperti teks tebal
        # dirender dengan benar dan tanda ** tidak tampil sebagai karakter.
        role = "user" if msg["role"] == "user" else "assistant"
        with st.chat_message(role, avatar="🧑‍🌾" if role == "user" else "🌿"):
            st.markdown(msg["content"], unsafe_allow_html=True)

    with st.form("diagnosis_form", clear_on_submit=False):
        st.markdown("#### Mulai pemeriksaan tanaman")
        c1, c2, c3 = st.columns(3)
        with c1:
            humidity = st.number_input("Kelembapan (%)", min_value=0, max_value=100, value=80, step=1)
        with c2:
            brown_spots = st.selectbox("Bercak coklat pada daun?", ["Ya", "Tidak"])
        with c3:
            yellow_leaves = st.selectbox("Daun menguning?", ["Ya", "Tidak"])
        submitted = st.form_submit_button("🌱 Analisis kondisi tanaman", type="primary", use_container_width=True)

    if submitted:
        bercak = "ya" if brown_spots == "Ya" else "tidak"
        kuning = "ya" if yellow_leaves == "Ya" else "tidak"
        result = analyze(float(humidity), bercak, kuning)
        st.session_state.messages.append({
            "role": "user",
            "content": f"Kelembapan {humidity}%, bercak coklat: {brown_spots.lower()}, daun menguning: {yellow_leaves.lower()}."
        })

        if result["diagnosis"]:
            diagnosis_text = " dan ".join(result["diagnosis"])
            response = f"**Hasil pemeriksaan awal**\n\n{diagnosis_text}."
        else:
            response = "Saya belum menemukan aturan yang cocok dengan kombinasi fakta tersebut. Pemeriksaan lebih lanjut diperlukan."

        if result["probability"] is not None:
            response += (
                f"\n\n**Peluang indikasi jamur:** {result['probability']*100:.2f}%"
                f"\n\n**Perbandingan Expected Utility**\n\n"
                f"- Semprot: {result['eu_semprot']:.2f}\n"
                f"- Tidak semprot: {result['eu_tidak']:.2f}\n\n"
                f"**Alternatif dengan nilai EU tertinggi:** {result['decision']}."
                "\n\nNilai ini berasal dari parameter simulasi untuk pembelajaran, bukan instruksi penggunaan bahan kimia."
            )
        elif "kurang_air" in result["fakta_akhir"]:
            response += "\n\nPeriksa media tanam dan kebutuhan air tanaman. Model Bayes dan utilitas untuk kekurangan air belum dikembangkan."
        else:
            response += "\n\nSilakan periksa gejala lain atau konsultasikan dengan orang yang memahami kesehatan tanaman."

        st.session_state.messages.append({"role": "assistant", "content": response})
        st.session_state.latest_result = result
        st.session_state.history.insert(0, {
            "waktu": datetime.now().strftime("%d-%m-%Y %H:%M"),
            "kelembapan": humidity,
            "bercak": brown_spots,
            "daun_kuning": yellow_leaves,
            "diagnosis": ", ".join(result["diagnosis"]) if result["diagnosis"] else "Belum teridentifikasi",
            "probabilitas_jamur": (
                f"{result['probability']*100:.2f}%" if result["probability"] is not None else "-"
            ),
            "keputusan": result["decision"] or "-",
            "detail": result,
        })
        st.rerun()

    if st.button("Mulai percakapan baru", use_container_width=False):
        st.session_state.messages = [{
            "role": "assistant",
            "content": "Percakapan baru dimulai. Silakan masukkan data tanaman untuk pemeriksaan berikutnya."
        }]
        st.rerun()

# -------------------- PAGE: ANALYSIS --------------------
elif page == "Hasil Analisis":
    st.subheader("📊 Hasil analisis")
    result = st.session_state.latest_result
    if not result:
        st.info("Belum ada hasil pemeriksaan. Buka menu Chat Diagnosa dan lakukan pemeriksaan terlebih dahulu.")
    else:
        st.markdown("#### Ringkasan pemeriksaan")
        c1, c2, c3 = st.columns(3)
        c1.metric("Kelembapan", f"{result['kelembapan']:.0f}%")
        c2.metric("Bercak coklat", result["bercak"].title())
        c3.metric("Daun menguning", result["kuning"].title())

        st.markdown("#### Kesimpulan Forward Chaining")
        st.write("**Fakta awal:**", ", ".join(result["fakta_awal"]))
        if result["trace"]:
            st.dataframe(pd.DataFrame([
                {"Aturan": x["aturan"], "Syarat": " AND ".join(x["syarat"]), "Kesimpulan": x["hasil"]}
                for x in result["trace"]
            ]), use_container_width=True, hide_index=True)
        else:
            st.warning("Tidak ada aturan yang aktif.")
        st.write("**Fakta akhir:**", ", ".join(result["fakta_akhir"]))
        st.write("**Diagnosis:**", ", ".join(result["diagnosis"]) if result["diagnosis"] else "Belum dapat ditentukan")

        if result["probability"] is not None:
            st.markdown("#### Perhitungan Teorema Bayes")
            st.metric("P(jamur | bukti)", f"{result['probability']*100:.2f}%")
            st.progress(float(result["probability"]))
            st.caption("Menggunakan prior dan likelihood simulasi serta asumsi independensi bersyarat (Naive Bayes).")

            st.markdown("#### Perbandingan Expected Utility")
            eu_df = pd.DataFrame({
                "Alternatif": ["Semprot", "Tidak semprot"],
                "Nilai EU": [result["eu_semprot"], result["eu_tidak"]],
            })
            # Grafik horizontal menjaga label alternatif tetap terbaca mendatar.
            bars = alt.Chart(eu_df).mark_bar(size=42, cornerRadiusEnd=5).encode(
                x=alt.X("Nilai EU:Q", title="Nilai Expected Utility", axis=alt.Axis(format=".2f")),
                y=alt.Y("Alternatif:N", sort=["Semprot", "Tidak semprot"], title=None),
                color=alt.value("#2e7654"),
                tooltip=[alt.Tooltip("Alternatif:N"), alt.Tooltip("Nilai EU:Q", format=".2f")],
            )
            labels = bars.mark_text(align="left", baseline="middle", dx=7, color="#20352b").encode(
                text=alt.Text("Nilai EU:Q", format=".2f")
            )
            st.altair_chart((bars + labels).properties(height=170), use_container_width=True)
            st.write(f"**Alternatif dengan EU tertinggi:** {result['decision']}")
            st.warning("Nilai utilitas merupakan poin simulasi untuk pembelajaran, bukan rekomendasi penggunaan fungisida.")
        elif "kurang_air" in result["fakta_akhir"]:
            st.info("Probabilitas Bayes dan Expected Utility untuk kekurangan air belum dihitung karena parameter khususnya belum tersedia.")

# -------------------- PAGE: HISTORY --------------------
elif page == "Riwayat Diagnosa":
    st.subheader("🗂️ Riwayat diagnosa")
    if not st.session_state.history:
        st.info("Riwayat masih kosong. Lakukan pemeriksaan melalui menu Chat Diagnosa.")
    else:
        visible = [{k: v for k, v in row.items() if k != "detail"} for row in st.session_state.history]
        st.dataframe(pd.DataFrame(visible), use_container_width=True, hide_index=True)
        csv = pd.DataFrame(visible).to_csv(index=False).encode("utf-8")
        st.download_button("⬇️ Unduh riwayat (CSV)", data=csv, file_name="riwayat_sipantas.csv", mime="text/csv")
        if st.button("Hapus seluruh riwayat"):
            st.session_state.history = []
            st.rerun()

# -------------------- PAGE: ABOUT --------------------
else:
    st.subheader("Tentang SIPANTAS")
    st.markdown("""
    <div class="panel">
      <h3>🌱 Smart Plant Assistant</h3>
      <p>SIPANTAS adalah prototipe sistem pakar pembelajaran untuk membantu menganalisis
      gejala tanaman berdasarkan fakta dan aturan yang tersedia.</p>
      <ul>
        <li><b>Forward Chaining:</b> menelusuri aturan dari fakta menuju kesimpulan.</li>
        <li><b>Teorema Bayes:</b> menghitung peluang indikasi jamur berdasarkan bukti.</li>
        <li><b>Expected Utility:</b> membandingkan nilai harapan dari alternatif simulasi.</li>
      </ul>
      <p><b>Batasan:</b> basis aturan masih sederhana dan parameter probabilitas/utilitas
      merupakan asumsi simulasi. Sistem belum divalidasi oleh ahli atau data lapangan,
      sehingga hasilnya tidak boleh menjadi satu-satunya dasar penanganan tanaman.</p>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")
st.markdown(
    '<div class="small-muted" style="text-align:center">SIPANTAS · Prototipe Sistem Pakar untuk Pembelajaran Kecerdasan Buatan</div>',
    unsafe_allow_html=True,
)
