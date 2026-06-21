import streamlit as st
import joblib
import numpy as np
import plotly.graph_objects as go

# ============================================================
# KONFIGURASI HALAMAN
# ============================================================
st.set_page_config(
    page_title="Stress Signal | Analisis Risiko Stres Digital",
    page_icon="◐",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# DESAIN — TOKEN & STYLE
# ============================================================
# Palet:
#   base      #0E1117   surface  #161B22   surface-2 #1C2230
#   teks      #E8E6E1   teks-mute #8C93A6
#   alert     #FF6B5B   aman     #4ADE9C   data      #7C9CFF
# Tipografi: Space Grotesk (display/angka), Inter (body), JetBrains Mono (data)

st.markdown("""
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet">

<style>
:root {
    --base: #0E1117;
    --surface: #161B22;
    --surface-2: #1C2230;
    --border: #2A3142;
    --text: #E8E6E1;
    --text-mute: #8C93A6;
    --alert: #FF6B5B;
    --safe: #4ADE9C;
    --data: #7C9CFF;
}

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.block-container { padding-top: 2rem; max-width: 1200px; }

/* ---------- HEADER ---------- */
.ss-eyebrow {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    letter-spacing: 0.18em;
    color: var(--data);
    text-transform: uppercase;
    margin-bottom: 0.4rem;
}
.ss-title {
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 700;
    font-size: 2.4rem;
    color: var(--text);
    line-height: 1.15;
    margin: 0 0 0.5rem 0;
}
.ss-sub {
    color: var(--text-mute);
    font-size: 0.95rem;
    max-width: 640px;
    line-height: 1.55;
    margin-bottom: 1.8rem;
}

/* ---------- METRIC CARDS ---------- */
.ss-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 1.1rem 1.3rem;
    height: 100%;
}
.ss-card-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--text-mute);
    margin-bottom: 0.5rem;
}
.ss-card-value {
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 700;
    font-size: 1.65rem;
    color: var(--text);
}
.ss-card-delta {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem;
    margin-top: 0.3rem;
}
.delta-up { color: var(--alert); }
.delta-down { color: var(--safe); }
.delta-neutral { color: var(--text-mute); }

/* ---------- SECTION LABEL ---------- */
.ss-section {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: var(--text-mute);
    border-bottom: 1px solid var(--border);
    padding-bottom: 0.5rem;
    margin: 2rem 0 1rem 0;
}

/* ---------- DIAGNOSIS PANEL ---------- */
.ss-diag {
    border-radius: 10px;
    padding: 1.6rem 1.8rem;
    border: 1px solid var(--border);
}
.ss-diag-high { background: linear-gradient(135deg, rgba(255,107,91,0.14), rgba(255,107,91,0.04)); border-color: rgba(255,107,91,0.35); }
.ss-diag-low { background: linear-gradient(135deg, rgba(74,222,156,0.14), rgba(74,222,156,0.04)); border-color: rgba(74,222,156,0.35); }
.ss-diag-tag {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    padding: 0.25rem 0.6rem;
    border-radius: 4px;
    display: inline-block;
    margin-bottom: 0.8rem;
}
.tag-high { background: rgba(255,107,91,0.18); color: var(--alert); }
.tag-low { background: rgba(74,222,156,0.18); color: var(--safe); }
.ss-diag-title {
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 700;
    font-size: 1.5rem;
    color: var(--text);
    margin-bottom: 0.6rem;
}
.ss-diag-body { color: var(--text-mute); font-size: 0.92rem; line-height: 1.6; }

/* ---------- SIDEBAR ---------- */
section[data-testid="stSidebar"] {
    background: var(--surface);
    border-right: 1px solid var(--border);
}
.ss-sidebar-head {
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 600;
    font-size: 1rem;
    color: var(--text);
    margin-bottom: 0.2rem;
}
.ss-sidebar-sub {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    color: var(--text-mute);
    letter-spacing: 0.06em;
    margin-bottom: 1.2rem;
}

/* Button */
div.stButton > button {
    background: var(--data);
    color: #0E1117;
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 600;
    border: none;
    border-radius: 8px;
    padding: 0.7rem 0;
    transition: opacity 0.15s ease;
}
div.stButton > button:hover { opacity: 0.85; color: #0E1117; }

/* Empty state */
.ss-empty {
    border: 1px dashed var(--border);
    border-radius: 10px;
    padding: 3rem 2rem;
    text-align: center;
    color: var(--text-mute);
}
.ss-empty-title {
    font-family: 'Space Grotesk', sans-serif;
    color: var(--text);
    font-size: 1.1rem;
    margin-bottom: 0.4rem;
}

footer, #MainMenu { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ============================================================
# REFERENSI RATA-RATA POPULASI (DATA TRAINING)
# ============================================================
# Dihitung langsung dari sleep_mobile_stress_dataset_15000.csv (15.000 baris,
# tanpa missing value) menggunakan df[cols].mean(). Kode perhitungannya:
#   POPULATION_MEAN = df[['daily_screen_time_hours', 'phone_usage_before_sleep_minutes',
#       'sleep_duration_hours', 'sleep_quality_score', 'caffeine_intake_cups',
#       'physical_activity_minutes', 'notifications_received_per_day',
#       'mental_fatigue_score']].mean().round(2).to_dict()
POPULATION_MEAN = {
    "screen_time": 5.50,
    "phone_before_sleep": 59.71,
    "sleep_duration": 6.51,
    "sleep_quality": 6.25,
    "caffeine": 2.00,
    "physical_act": 59.16,
    "notifications": 160.89,
    "mental_fatigue": 6.87,
}
# RADAR_MAX disesuaikan dengan nilai maksimum aktual pada dataset (bukan rentang
# slider) supaya radar chart proporsional terhadap sebaran data sungguhan:
#   daily_screen_time_hours (1-10), phone_usage_before_sleep_minutes (0-119),
#   sleep_duration_hours (4-9), sleep_quality_score (1-10), caffeine_intake_cups (0-4),
#   physical_activity_minutes (0-119), notifications_received_per_day (20-299),
#   mental_fatigue_score (1-10)
RADAR_MAX = {
    "screen_time": 10, "phone_before_sleep": 120, "sleep_duration": 10,
    "sleep_quality": 10, "caffeine": 4, "physical_act": 120,
    "notifications": 300, "mental_fatigue": 10,
}
RADAR_LABELS = {
    "screen_time": "Screen Time", "phone_before_sleep": "HP Sebelum Tidur",
    "sleep_duration": "Durasi Tidur", "sleep_quality": "Kualitas Tidur",
    "caffeine": "Kafein", "physical_act": "Aktivitas Fisik",
    "notifications": "Notifikasi", "mental_fatigue": "Kelelahan Mental",
}

def format_jam_menit(nilai_desimal: float) -> str:
    """Menerjemahkan jam dalam format desimal (mis. 4.86) ke format jam:menit (mis. 4j 52m).
    Slider 'Jam' di sidebar pakai skala desimal (umum dipakai untuk data numerik di ML),
    bukan format jam:menit biasa — caption ini membantu pengguna awam membacanya."""
    jam = int(nilai_desimal)
    menit = round((nilai_desimal - jam) * 60)
    if menit == 60:  # pembulatan ke atas, mis. 4.999 -> 5j 0m
        jam += 1
        menit = 0
    return f"≈ {jam}j {menit}m"

# ============================================================
# HEADER
# ============================================================
st.markdown('<div class="ss-eyebrow">STRESS SIGNAL · SVM ANALYTICS</div>', unsafe_allow_html=True)
st.markdown('<div class="ss-title">Dashboard Analisis Risiko Stres Digital</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="ss-sub">Model klasifikasi Support Vector Machine memetakan pola perilaku digital '
    'dan gaya hidup harian Anda terhadap risiko stres, dibandingkan dengan rata-rata populasi data training.</div>',
    unsafe_allow_html=True
)

def fmt_jam_menit(jam_desimal):
    """Ubah angka jam desimal (mis. 4.86) jadi format 'Xj Ym' yang mudah dibaca."""
    total_menit = round(jam_desimal * 60)
    j, m = divmod(total_menit, 60)
    return f"≈ {j}j {m}m"

try:
    model = joblib.load('svm_model.pkl')
    scaler = joblib.load('scaler.pkl')

    # ============================================================
    # SIDEBAR — INPUT
    # ============================================================
    with st.sidebar:
        st.markdown('<div class="ss-sidebar-head">Input Parameter</div>', unsafe_allow_html=True)
        st.markdown('<div class="ss-sidebar-sub">11 VARIABEL · GAYA HIDUP DIGITAL</div>', unsafe_allow_html=True)

        age = st.number_input("Usia", 18, 59, 25)

        gender_input = st.selectbox("Gender", ["Female", "Male", "Other"])
        gender_map = {"Female": 0, "Male": 1, "Other": 2}
        gender = gender_map[gender_input]

        occ_input = st.selectbox("Pekerjaan",
            ['Designer', 'Doctor', 'Freelancer', 'Manager', 'Researcher', 'Software Engineer', 'Student', 'Teacher'])
        occ_map = {'Designer': 0, 'Doctor': 1, 'Freelancer': 2, 'Manager': 3, 'Researcher': 4,
                   'Software Engineer': 5, 'Student': 6, 'Teacher': 7}
        occupation = occ_map[occ_input]

        st.markdown("---")

        screen_time = st.slider("Screen Time Harian (Jam)", 1.0, 10.0, 5.5, step=0.25)
        st.caption(fmt_jam_menit(screen_time))
        phone_before_sleep = st.slider("Main HP Sebelum Tidur (Menit)", 0, 119, 60, step=5)
        sleep_duration = st.slider("Durasi Tidur (Jam)", 4.0, 9.0, 6.5, step=0.25)
        st.caption(fmt_jam_menit(sleep_duration))
        sleep_quality = st.slider("Skor Kualitas Tidur (1-10)", 1.0, 10.0, 6.0, step=0.5)
        caffeine = st.slider("Konsumsi Kafein (Gelas/Hari)", 0, 4, 2, step=1)
        physical_act = st.slider("Aktivitas Fisik (Menit/Hari)", 0, 119, 60, step=5)
        notifications = st.slider("Notifikasi HP per Hari", 20, 299, 160, step=10)
        mental_fatigue = st.slider("Skor Kelelahan Mental (1-10)", 1.0, 10.0, 6.5, step=0.5)

        st.markdown("<br>", unsafe_allow_html=True)
        run = st.button("Jalankan Prediksi", use_container_width=True)

    user_values = {
        "screen_time": screen_time, "phone_before_sleep": phone_before_sleep,
        "sleep_duration": sleep_duration, "sleep_quality": sleep_quality,
        "caffeine": caffeine, "physical_act": physical_act,
        "notifications": notifications, "mental_fatigue": mental_fatigue,
    }

    # ============================================================
    # METRIC CARDS (selalu tampil, live update dari slider)
    # ============================================================
    st.markdown('<div class="ss-section">Ringkasan Parameter</div>', unsafe_allow_html=True)
    mc1, mc2, mc3, mc4 = st.columns(4)

    def metric_card(col, label, value, ref, unit=""):
        delta = value - ref
        if abs(delta) < 0.05 * max(ref, 1):
            cls, sign = "delta-neutral", "≈"
        elif delta > 0:
            cls, sign = "delta-up", "▲"
        else:
            cls, sign = "delta-down", "▼"
        col.markdown(f"""
        <div class="ss-card">
            <div class="ss-card-label">{label}</div>
            <div class="ss-card-value">{value:.1f}{unit}</div>
            <div class="ss-card-delta {cls}">{sign} {abs(delta):.1f}{unit} vs rata-rata</div>
        </div>
        """, unsafe_allow_html=True)

    metric_card(mc1, "Screen Time", screen_time, POPULATION_MEAN["screen_time"], "j")
    metric_card(mc2, "Durasi Tidur", sleep_duration, POPULATION_MEAN["sleep_duration"], "j")
    metric_card(mc3, "Kelelahan Mental", mental_fatigue, POPULATION_MEAN["mental_fatigue"])
    metric_card(mc4, "Notifikasi/Hari", notifications, POPULATION_MEAN["notifications"])

    # ============================================================
    # RADAR CHART — PERBANDINGAN VS RATA-RATA POPULASI
    # ============================================================
    st.markdown('<div class="ss-section">Profil Anda vs Rata-Rata Populasi</div>', unsafe_allow_html=True)

    categories = list(RADAR_LABELS.values())
    user_norm = [user_values[k] / RADAR_MAX[k] * 100 for k in RADAR_LABELS]
    pop_norm = [POPULATION_MEAN[k] / RADAR_MAX[k] * 100 for k in RADAR_LABELS]

    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=pop_norm + [pop_norm[0]], theta=categories + [categories[0]],
        fill='toself', name='Rata-rata populasi',
        line=dict(color='#7C9CFF', width=1.5),
        fillcolor='rgba(124,156,255,0.12)'
    ))
    fig.add_trace(go.Scatterpolar(
        r=user_norm + [user_norm[0]], theta=categories + [categories[0]],
        fill='toself', name='Input Anda',
        line=dict(color='#FF6B5B', width=2),
        fillcolor='rgba(255,107,91,0.18)'
    ))
    fig.update_layout(
        polar=dict(
            bgcolor='rgba(0,0,0,0)',
            radialaxis=dict(visible=True, range=[0, 100], showticklabels=False, gridcolor='#2A3142'),
            angularaxis=dict(gridcolor='#2A3142', color='#8C93A6')
        ),
        showlegend=True,
        legend=dict(orientation='h', yanchor='bottom', y=1.05, x=0.5, xanchor='center',
                    font=dict(color='#E8E6E1', family='Inter')),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#E8E6E1', family='Inter'),
        margin=dict(t=40, b=20, l=40, r=40),
        height=420
    )
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Skala dinormalisasi 0–100% terhadap rentang wajar tiap variabel, agar variabel dengan satuan berbeda (jam, menit, skor) bisa dibandingkan dalam satu grafik.")

    # ============================================================
    # HASIL PREDIKSI
    # ============================================================
    st.markdown('<div class="ss-section">Hasil Diagnosis</div>', unsafe_allow_html=True)

    if run:
        input_data = np.array([[age, gender, occupation, screen_time, phone_before_sleep,
                                sleep_duration, sleep_quality, caffeine, physical_act,
                                notifications, mental_fatigue]])
        scaled_data = scaler.transform(input_data)
        prediction = model.predict(scaled_data)

        if prediction[0] == 1:
            st.markdown(f"""
            <div class="ss-diag ss-diag-high">
                <span class="ss-diag-tag tag-high">Risiko Tinggi</span>
                <div class="ss-diag-title">Indikasi Stres Tinggi (High Stress)</div>
                <div class="ss-diag-body">Kombinasi metrik digital dan gaya hidup Anda mengindikasikan beban
                mental yang tinggi. Lihat radar di atas untuk variabel mana yang menyimpang paling jauh dari
                rata-rata populasi — itu adalah titik awal yang baik untuk perbaikan, misalnya mengurangi
                interaksi layar menjelang tidur atau memperbaiki durasi istirahat.</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="ss-diag ss-diag-low">
                <span class="ss-diag-tag tag-low">Risiko Rendah</span>
                <div class="ss-diag-title">Indikasi Stres Rendah (Low Stress)</div>
                <div class="ss-diag-body">Gaya hidup digital Anda terpantau seimbang dibandingkan rata-rata
                populasi pada radar di atas. Pertahankan rutinitas aktivitas fisik dan pola tidur Anda saat ini.</div>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="ss-empty">
            <div class="ss-empty-title">Belum ada hasil prediksi</div>
            Atur parameter di panel kiri, lalu klik <b>Jalankan Prediksi</b> untuk melihat diagnosis model.
        </div>
        """, unsafe_allow_html=True)

except FileNotFoundError:
    st.error("File model tidak ditemukan. Pastikan 'svm_model.pkl' dan 'scaler.pkl' berada di folder yang sama dengan app.py — keduanya dihasilkan dari notebook data_mining.ipynb pada bagian IV.6 Deployment.")
except Exception as e:
    st.error(f"Terjadi kesalahan sistem: {e}")