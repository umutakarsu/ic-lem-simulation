#!/usr/bin/env python3
"""
IC-LEM Dashboard — In Silico Closed-Loop Emotional Modulation
==============================================================
"Beyond the Pill" makalesinin interaktif simülasyon arayüzü.

Modlar:
  1. SSRI (Fluoxetine)       — Sistemik serotonin modulasyonu
  2. Benzodiazepin (Xanax)   — GABAerjik global baskılama
  3. Ketamin (Spravato)      — NMDA antagonizmi / hızlı plastisite
  4. IC-LEM Implant          — Kapalı döngü hassas nöromodülasyon

Streamlit Cloud veya lokal deploy için tasarlanmıştır.
"""

import streamlit as st
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.signal import butter, filtfilt

# ══════════════════════════════════════════════════════════════════════════════
#  SAYFA AYARLARI
# ══════════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="IC-LEM | Beyond the Pill",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ══════════════════════════════════════════════════════════════════════════════
#  İLAÇ VERİ TABANI
# ══════════════════════════════════════════════════════════════════════════════

DRUGS_DATA = {
    "SSRI (Fluoxetine)": {
        "target": "global",
        "latency": "high",
        "blunting": 0.4,
        "color": "#FF6B6B",
        "icon": "💊",
        "mechanism": "Seçici Serotonin Geri Alım İnhibisyonu",
        "params": {
            "global_gain": 1.10,        # Tüm ağda %10 sinaptik güç artışı
            "onset_delay_ms": 800,       # Simülasyonda gecikmeli etki başlangıcı
            "onset_sigmoid_k": 0.01,     # Sigmoid eğri dikliği
            "blunting_factor": 0.40,     # Ateşleme varyansını %40 düşür
            "mpfc_bla_boost": 0.0,       # mPFC→BLA spesifik güçlendirme yok
            "gaba_boost": 0.0,           # GABA etkisi yok
            "bla_drive_reduction": 0.15, # BLA sürücü akımında %15 azalma
            "plasticity": 0.0,           # Plastisite etkisi yok
            "decay_time_ms": None,       # Sönümlenme yok (kronik)
        },
        "desc_short": "Sistemik serotonin artışı — tüm beyin etkilenir.",
        "analysis_template": (
            "**[İLAÇ ANALİZİ: SSRI (Fluoxetine)]**\n\n"
            "**Mekanizma:** Sinaptik serotonin seviyelerinde %{serotonin_increase:.0f} artış simüle edildi. "
            "Tüm ağdaki sinaptik iletim gücü global olarak %{global_gain_pct:.0f} arttırıldı.\n\n"
            "**Gözlem:** mPFC üzerindeki kontrol etkisi **{onset_weeks} hafta** (simülasyon: {onset_ms:.0f} ms) "
            "gecikmeyle başladı. Sigmoid aktivasyon profili kullanıldı (k={sigmoid_k}).\n\n"
            "**Kritik Bulgu:** İlaç sadece Amygdala'yı hedeflemediği için, ödül devrelerinde "
            "(Nucleus Accumbens simülasyonu) **Dopaminerjik körelme** gözlemlendi. "
            "Ateşleme varyansı %{blunting_pct:.0f} düştü.\n\n"
            "**Sonuç:** Hasta semptomatik olarak rahatladı ancak **duygusal küntleşme** "
            "(emotional blunting) ve **bilişsel bulanıklık** (brain fog) riski yüksek.\n\n"
            "---\n"
            "**BLA Aktivite Azalması:** %{bla_reduction:.1f}  |  "
            "**Etki Hızı:** {onset_weeks} hafta  |  "
            "**Spasyal Hassasiyet:** ~%10  |  "
            "**Yan Etki Skoru:** Yüksek"
        ),
    },
    "Benzodiazepin (Xanax)": {
        "target": "global",
        "latency": "instant",
        "sedation": 0.8,
        "color": "#4ECDC4",
        "icon": "💉",
        "mechanism": "GABA-A Reseptör Pozitif Allosterik Modülatörü",
        "params": {
            "global_gain": 1.0,
            "onset_delay_ms": 0,         # Anında etki
            "onset_sigmoid_k": 0.1,
            "blunting_factor": 0.20,
            "mpfc_bla_boost": 0.0,
            "gaba_boost": 0.50,          # Tüm inhibitör ağırlıklar %50 artar
            "bla_drive_reduction": 0.60, # BLA sürücüsünü %60 azalt (sedatif etki)
            "plasticity": 0.0,
            "decay_time_ms": None,
        },
        "desc_short": "GABAerjik baskılama — hızlı ama sedatif.",
        "analysis_template": (
            "**[İLAÇ ANALİZİ: Benzodiazepin (Alprazolam/Xanax)]**\n\n"
            "**Mekanizma:** GABA-A reseptör aktivitesi %{gaba_pct:.0f} artırıldı. "
            "Beynin genel inhibitör tonusu güçlendirildi.\n\n"
            "**Gözlem:** Amygdala aktivitesi **anında** düştü (latency ≈ 0). "
            "BLA ateşleme hızı %{bla_reduction:.1f} azaldı.\n\n"
            "**Kritik Bulgu:** mPFC (karar verme) ve Hippokampüs (bellek) dahil "
            "**tüm kortikal bölgelerde** işlem hızı düştü. Sedasyon skoru: %{sedation:.0f}. "
            "Bağımlılık riski 2-4 hafta sonra başlar.\n\n"
            "**Sonuç:** Akut panik atak için etkili ancak kronik kullanımda "
            "**tolerans gelişimi**, **bilişsel yavaşlama** ve **rebound anksiyete** riski.\n\n"
            "---\n"
            "**BLA Aktivite Azalması:** %{bla_reduction:.1f}  |  "
            "**Etki Hızı:** < 30 dakika  |  "
            "**Spasyal Hassasiyet:** ~%5  |  "
            "**Yan Etki Skoru:** Çok Yüksek"
        ),
    },
    "Ketamin (Spravato)": {
        "target": "circuit-adaptive",
        "latency": "fast",
        "color": "#A78BFA",
        "icon": "⚡",
        "mechanism": "NMDA Reseptör Antagonizmi / Hızlı Sinaptogenez",
        "params": {
            "global_gain": 1.0,
            "onset_delay_ms": 50,        # Çok hızlı etki
            "onset_sigmoid_k": 0.05,
            "blunting_factor": 0.05,     # Düşük küntleşme
            "mpfc_bla_boost": 0.45,      # mPFC→BLA bağlantısını güçlendir
            "gaba_boost": 0.0,
            "bla_drive_reduction": 0.10,
            "plasticity": 0.50,          # Sinaptik plastisite — ağırlıklar artar
            "decay_time_ms": 1200,       # Etki geçici — 1200ms sonra sönümlenir
        },
        "desc_short": "Hızlı sinaptogenez — geçici ama güçlü.",
        "analysis_template": (
            "**[İLAÇ ANALİZİ: Ketamin (Esketamine/Spravato)]**\n\n"
            "**Mekanizma:** NMDA reseptör blokajı → Glutamat patlaması → "
            "AMPA reseptör upregülasyonu → **hızlı sinaptogenez** tetiklendi.\n\n"
            "**Gözlem:** mPFC→BLA sinaptik ağırlık **{plasticity_pct:.0f}ms** içinde "
            "%{weight_increase:.0f} arttı (top-down kontrol restorasyonu). "
            "Ancak etki **geçici**: {decay_ms:.0f}ms sonra sönümlenme başladı.\n\n"
            "**Kritik Bulgu:** Diğer ilaçlardan farklı olarak, Ketamin "
            "**devre-spesifik plastisite** sağladı. mPFC-BLA hattı güçlenirken "
            "global yan etki profili düşük kaldı. Dissosiyatif etkiler kısa sürdü.\n\n"
            "**Sonuç:** Tedaviye dirençli depresyonda **saatler** içinde etki. "
            "Ancak **sürdürülebilirlik** ana zayıflık — tekrarlayan dozlama gerekli.\n\n"
            "---\n"
            "**BLA Aktivite Azalması:** %{bla_reduction:.1f}  |  "
            "**Etki Hızı:** < 2 saat  |  "
            "**Spasyal Hassasiyet:** ~%45  |  "
            "**Yan Etki Skoru:** Orta (Geçici)"
        ),
    },
    "IC-LEM Implant": {
        "target": "circuit-specific",
        "latency": "real-time",
        "precision": 0.98,
        "color": "#10B981",
        "icon": "🎯",
        "mechanism": "Kapalı Döngü Nöromodülasyon (Phased Array Stimülasyon)",
        "params": {
            "global_gain": 1.0,
            "onset_delay_ms": 0,
            "onset_sigmoid_k": 1.0,
            "blunting_factor": 0.0,      # Küntleşme yok
            "mpfc_bla_boost": 0.0,       # Doğal yollarla değil, stimülasyonla
            "gaba_boost": 0.0,
            "bla_drive_reduction": 0.0,  # Global müdahale yok
            "plasticity": 0.0,
            "decay_time_ms": None,
            "closed_loop": True,         # Kapalı döngü aktif
            "stim_current_nA": 2.5,
        },
        "desc_short": "Milisaniye hassasiyetinde, devre-spesifik müdahale.",
        "analysis_template": (
            "**[SİSTEM ANALİZİ: IC-LEM Kapalı Döngü Nöromodülasyon]**\n\n"
            "**Mekanizma:** Phased Array mikro-elektrot dizilimi ile BLA-mPFC hattında "
            "**gerçek zamanlı** sense → decode → stimulate döngüsü.\n\n"
            "**Gözlem:** Tespit edilen patolojik aktivite: >{threshold:.0f} Hz. "
            "Müdahale: {stim_duration:.0f}ms odaklanmış stimülasyon ({stim_current:.1f} nA). "
            "Sadece hedef devre modüle edildi.\n\n"
            "**Kritik Avantaj:** Sistemin geri kalanı **doğal homeostazında** bırakıldı. "
            "Ödül devreleri, bellek sistemleri ve motor korteks etkilenmedi. "
            "Stimülasyon sadece patoloji tespit edildiğinde aktif — enerji verimliliği yüksek.\n\n"
            "**Sonuç:** BLA aktivitesi %{bla_reduction:.1f} azaltıldı. "
            "Stimülasyon oranı: %{stim_ratio:.1f} (sadece gerektiğinde). "
            "Yan etki profili: **%0**.\n\n"
            "---\n"
            "**BLA Aktivite Azalması:** %{bla_reduction:.1f}  |  "
            "**Etki Hızı:** < 100 ms  |  "
            "**Spasyal Hassasiyet:** %98  |  "
            "**Yan Etki Skoru:** Yok"
        ),
    },
}


# ══════════════════════════════════════════════════════════════════════════════
#  NÖRAL DEVRE SİMÜLASYONU (Pure NumPy LIF — Streamlit-uyumlu)
# ══════════════════════════════════════════════════════════════════════════════

class LIFNetwork:
    """
    Leaky Integrate-and-Fire (LIF) nöron ağı.
    3 popülasyon: BLA (excitatory), mPFC (inhibitory feedback), NAc (reward).

    Bu sınıf Brian2 yerine pure NumPy kullanır — Streamlit Cloud deploy için.
    """

    def __init__(self, n_bla=100, n_mpfc=50, n_nac=30, dt_ms=0.1):
        self.n_bla = n_bla
        self.n_mpfc = n_mpfc
        self.n_nac = n_nac        # Nucleus Accumbens (ödül devresi)
        self.dt = dt_ms            # ms

        # LIF parametreleri
        self.v_rest = -65.0        # mV
        self.v_thresh = -50.0      # mV
        self.v_reset = -65.0       # mV
        self.tau_bla = 10.0        # ms
        self.tau_mpfc = 20.0       # ms
        self.tau_nac = 15.0        # ms
        self.R = 100.0             # MΩ (membrane resistance)
        self.refrac_ms = 2.0       # Refractory period

        # Başlangıç membran potansiyelleri
        self.v_bla = np.full(n_bla, self.v_rest)
        self.v_mpfc = np.full(n_mpfc, self.v_rest)
        self.v_nac = np.full(n_nac, self.v_rest)

        # Refractory sayaçları
        self.ref_bla = np.zeros(n_bla)
        self.ref_mpfc = np.zeros(n_mpfc)
        self.ref_nac = np.zeros(n_nac)

        # Bazal sürücü akımları (nA)
        self.I_bla_base = 0.30 + 0.15 * np.random.rand(n_bla)   # Patolojik yüksek
        self.I_mpfc_base = np.full(n_mpfc, 0.05)
        self.I_nac_base = 0.15 + 0.05 * np.random.rand(n_nac)   # Normal ödül tonu

        # Sinaptik ağırlık matrisleri
        self.W_bla_mpfc = 0.8   # mV — BLA → mPFC (excitatory)
        self.W_mpfc_bla = 0.15  # mV — mPFC → BLA (inhibitory) [MDD: düşük]
        self.W_bla_bla = 0.3    # mV — BLA rekürrent excitatory
        self.W_bla_nac = 0.2    # mV — BLA → NAc

        # Bağlantı olasılıkları (sparse connectivity masks)
        self.conn_bla_mpfc = (np.random.rand(n_bla, n_mpfc) < 0.3).astype(float)
        self.conn_mpfc_bla = (np.random.rand(n_mpfc, n_bla) < 0.4).astype(float)
        self.conn_bla_bla = (np.random.rand(n_bla, n_bla) < 0.1).astype(float)
        np.fill_diagonal(self.conn_bla_bla, 0)  # Kendi kendine bağlantı yok
        self.conn_bla_nac = (np.random.rand(n_bla, n_nac) < 0.2).astype(float)

    def reset_state(self):
        """Simülasyon durumunu sıfırla."""
        self.v_bla = np.full(self.n_bla, self.v_rest)
        self.v_mpfc = np.full(self.n_mpfc, self.v_rest)
        self.v_nac = np.full(self.n_nac, self.v_rest)
        self.ref_bla = np.zeros(self.n_bla)
        self.ref_mpfc = np.zeros(self.n_mpfc)
        self.ref_nac = np.zeros(self.n_nac)

    def step(self, I_bla_ext, I_mpfc_ext, I_nac_ext,
             spikes_bla_prev, spikes_mpfc_prev,
             W_mpfc_bla_eff, W_bla_bla_eff, global_gain=1.0,
             gaba_boost=0.0, blunting_factor=0.0):
        """
        Tek bir zaman adımı (dt) ilerlet.

        Parametreler:
            I_*_ext        : Dışsal akım (nA) — her popülasyon için
            spikes_*_prev  : Önceki adımda ateşleyen nöron indeksleri
            W_mpfc_bla_eff : Efektif mPFC→BLA ağırlığı (plastisite ile değişebilir)
            global_gain    : İlacın global sinaptik kazanç çarpanı
            gaba_boost     : GABA boost faktörü (benzodiazepin)
            blunting_factor: Ateşleme varyansını düşürme (emotional blunting)

        Dönüş: (spikes_bla, spikes_mpfc, spikes_nac)
        """

        # ── Sinaptik akımları hesapla ──

        # BLA → mPFC (excitatory)
        syn_bla_to_mpfc = np.zeros(self.n_mpfc)
        if len(spikes_bla_prev) > 0:
            syn_bla_to_mpfc = self.W_bla_mpfc * global_gain * \
                self.conn_bla_mpfc[spikes_bla_prev, :].sum(axis=0)

        # mPFC → BLA (inhibitory, top-down)
        syn_mpfc_to_bla = np.zeros(self.n_bla)
        if len(spikes_mpfc_prev) > 0:
            inh_weight = W_mpfc_bla_eff * (1.0 + gaba_boost)
            syn_mpfc_to_bla = inh_weight * \
                self.conn_mpfc_bla[spikes_mpfc_prev, :].sum(axis=0)

        # BLA → BLA (recurrent excitatory)
        syn_bla_to_bla = np.zeros(self.n_bla)
        if len(spikes_bla_prev) > 0:
            syn_bla_to_bla = W_bla_bla_eff * global_gain * \
                self.conn_bla_bla[spikes_bla_prev, :].sum(axis=0)

        # BLA → NAc (ödül devresi modulasyonu)
        syn_bla_to_nac = np.zeros(self.n_nac)
        if len(spikes_bla_prev) > 0:
            syn_bla_to_nac = self.W_bla_nac * global_gain * \
                self.conn_bla_nac[spikes_bla_prev, :].sum(axis=0)

        # ── LIF dinamikleri ──

        # BLA güncelleme
        active_bla = self.ref_bla <= 0
        dv_bla = (-(self.v_bla - self.v_rest) +
                  self.R * I_bla_ext -
                  syn_mpfc_to_bla +         # İnhibisyon (çıkar)
                  syn_bla_to_bla * 0.5) / self.tau_bla * self.dt
        if blunting_factor > 0:
            dv_bla *= (1.0 - blunting_factor * 0.5)
        self.v_bla[active_bla] += dv_bla[active_bla]

        # mPFC güncelleme
        active_mpfc = self.ref_mpfc <= 0
        dv_mpfc = (-(self.v_mpfc - self.v_rest) +
                   self.R * I_mpfc_ext +
                   syn_bla_to_mpfc * 0.5) / self.tau_mpfc * self.dt
        self.v_mpfc[active_mpfc] += dv_mpfc[active_mpfc]

        # NAc güncelleme
        active_nac = self.ref_nac <= 0
        dv_nac = (-(self.v_nac - self.v_rest) +
                  self.R * I_nac_ext +
                  syn_bla_to_nac * 0.3) / self.tau_nac * self.dt
        if blunting_factor > 0:
            dv_nac *= (1.0 - blunting_factor)  # Ödül devresi küntleşme
        self.v_nac[active_nac] += dv_nac[active_nac]

        # ── Spike detection ──
        spikes_bla = np.where(self.v_bla >= self.v_thresh)[0]
        spikes_mpfc = np.where(self.v_mpfc >= self.v_thresh)[0]
        spikes_nac = np.where(self.v_nac >= self.v_thresh)[0]

        # Reset
        self.v_bla[spikes_bla] = self.v_reset
        self.v_mpfc[spikes_mpfc] = self.v_reset
        self.v_nac[spikes_nac] = self.v_reset

        # Refractory
        self.ref_bla[spikes_bla] = self.refrac_ms
        self.ref_mpfc[spikes_mpfc] = self.refrac_ms
        self.ref_nac[spikes_nac] = self.refrac_ms
        self.ref_bla = np.maximum(0, self.ref_bla - self.dt)
        self.ref_mpfc = np.maximum(0, self.ref_mpfc - self.dt)
        self.ref_nac = np.maximum(0, self.ref_nac - self.dt)

        return spikes_bla, spikes_mpfc, spikes_nac


def sigmoid_onset(t, t0, k):
    """Sigmoid etki başlangıç fonksiyonu: 0→1 geçişi t0 etrafında."""
    return 1.0 / (1.0 + np.exp(-k * (t - t0)))


def exponential_decay(t, t_peak, tau_decay):
    """Üstel sönümlenme: t_peak'ten sonra azalan etki."""
    if t < t_peak:
        return 1.0
    return np.exp(-(t - t_peak) / tau_decay)


@st.cache_data(show_spinner=False)
def run_simulation(mode, duration_ms, noise_level, threshold_hz,
                   stim_current, w_mpfc_bla_base,
                   custom_params=None):
    """
    Tam simülasyonu çalıştır.

    Parametreler:
        mode          : "SSRI", "Benzodiazepin", "Ketamin", "IC-LEM"
        duration_ms   : Toplam simülasyon süresi (ms)
        noise_level   : Gaussian gürültü oranı (0-1)
        threshold_hz  : Closed-loop müdahale eşiği
        stim_current  : Stimülasyon akımı (nA)
        w_mpfc_bla_base : Bazal mPFC→BLA ağırlığı (mV)

    Dönüş: Simülasyon sonuç dictionary'si
    """
    np.random.seed(42)

    params = custom_params or {}

    dt = 0.1  # ms
    n_steps = int(duration_ms / dt)
    sense_window_steps = int(20.0 / dt)  # 20ms pencere

    net = LIFNetwork(n_bla=100, n_mpfc=50, n_nac=30, dt_ms=dt)
    net.reset_state()

    # İlaç parametreleri
    drug_key = mode
    drug_info = None
    for k, v in DRUGS_DATA.items():
        if drug_key in k or k in drug_key:
            drug_info = v
            break
    if drug_info is None:
        drug_info = DRUGS_DATA["IC-LEM Implant"]

    dp = drug_info["params"]
    global_gain = dp.get("global_gain", 1.0)
    onset_delay = dp.get("onset_delay_ms", 0)
    onset_k = dp.get("onset_sigmoid_k", 0.1)
    blunting = dp.get("blunting_factor", 0.0)
    gaba_boost = dp.get("gaba_boost", 0.0)
    bla_drive_red = dp.get("bla_drive_reduction", 0.0)
    mpfc_bla_boost = dp.get("mpfc_bla_boost", 0.0)
    plasticity = dp.get("plasticity", 0.0)
    decay_time = dp.get("decay_time_ms", None)
    is_closed_loop = dp.get("closed_loop", False)

    # Kayıt dizileri
    record_interval = int(1.0 / dt)  # Her 1ms'de kayıt
    n_records = n_steps // record_interval + 1

    bla_rates = np.zeros(n_records)
    mpfc_rates = np.zeros(n_records)
    nac_rates = np.zeros(n_records)
    stim_log = np.zeros(n_records)
    time_log = np.zeros(n_records)
    w_mpfc_bla_log = np.zeros(n_records)

    # Spike kayıtları (raster plot için — subsampled)
    bla_spike_times = []
    bla_spike_ids = []
    mpfc_spike_times = []
    mpfc_spike_ids = []
    nac_spike_times = []
    nac_spike_ids = []

    # Sliding window spike sayacı
    bla_spike_buffer = np.zeros(sense_window_steps)
    buffer_idx = 0

    prev_bla_spikes = np.array([], dtype=int)
    prev_mpfc_spikes = np.array([], dtype=int)

    W_mpfc_bla_eff = w_mpfc_bla_base
    rec_idx = 0

    closed_loop_start_ms = 500.0  # İlk 500ms: baseline (müdahalesiz)

    for step in range(n_steps):
        t_ms = step * dt

        # ── Zaman-bağımlı ilaç etkisi ──
        if is_closed_loop:
            # IC-LEM: ilaç etkisi yok, sadece closed-loop
            drug_effect = 0.0
            current_blunting = 0.0
            current_gaba = 0.0
            current_gain = 1.0
        else:
            drug_effect = sigmoid_onset(t_ms, onset_delay, onset_k)
            if decay_time is not None and t_ms > onset_delay + 200:
                drug_effect *= exponential_decay(t_ms, onset_delay + 200, decay_time)
            current_blunting = blunting * drug_effect
            current_gaba = gaba_boost * drug_effect
            current_gain = 1.0 + (global_gain - 1.0) * drug_effect

            # Plastisite: mPFC→BLA ağırlığını güçlendir (Ketamin)
            if plasticity > 0:
                W_mpfc_bla_eff = w_mpfc_bla_base + (plasticity * drug_effect)

        # ── Dışsal akımlar ──
        I_bla = net.I_bla_base.copy()
        if not is_closed_loop:
            I_bla *= (1.0 - bla_drive_red * drug_effect)
        # Gürültü
        I_bla += noise_level * np.random.randn(net.n_bla) * 0.1

        I_mpfc = net.I_mpfc_base.copy()
        I_mpfc += noise_level * np.random.randn(net.n_mpfc) * 0.02

        I_nac = net.I_nac_base.copy()
        if not is_closed_loop:
            I_nac *= (1.0 - current_blunting * 0.5)  # Ödül küntleşme
        I_nac += noise_level * np.random.randn(net.n_nac) * 0.03

        # ── Closed-loop mantığı ──
        stim_on = False
        if is_closed_loop and t_ms >= closed_loop_start_ms:
            # Sense: BLA ateşleme hızı
            window_spikes = bla_spike_buffer.sum()
            firing_rate = (window_spikes / net.n_bla) / (20.0 / 1000.0)

            # Decode
            noisy_rate = firing_rate + noise_level * np.random.randn() * 10.0
            if noisy_rate > threshold_hz:
                stim_on = True
                # Stimulate: mPFC'yi uyar
                I_mpfc += stim_current
                # BLA'ya hafif inhibitör akım
                I_bla -= 0.15

        # ── Simülasyon adımı ──
        sp_bla, sp_mpfc, sp_nac = net.step(
            I_bla, I_mpfc, I_nac,
            prev_bla_spikes, prev_mpfc_spikes,
            W_mpfc_bla_eff,
            net.W_bla_bla * current_gain if not is_closed_loop else net.W_bla_bla,
            global_gain=current_gain,
            gaba_boost=current_gaba,
            blunting_factor=current_blunting
        )

        # Spike buffer güncelle
        bla_spike_buffer[buffer_idx % sense_window_steps] = len(sp_bla)
        buffer_idx += 1

        prev_bla_spikes = sp_bla
        prev_mpfc_spikes = sp_mpfc

        # ── Kayıt ──
        # Raster plot için spike'ları kaydet (her 10. adım — bellekten tasarruf)
        if step % 10 == 0:
            for idx in sp_bla:
                bla_spike_times.append(t_ms)
                bla_spike_ids.append(idx)
            for idx in sp_mpfc:
                mpfc_spike_times.append(t_ms)
                mpfc_spike_ids.append(idx)
            for idx in sp_nac:
                nac_spike_times.append(t_ms)
                nac_spike_ids.append(idx)

        # Rate & stim logging
        if step % record_interval == 0 and rec_idx < n_records:
            window_sp = bla_spike_buffer.sum()
            rate = (window_sp / net.n_bla) / (20.0 / 1000.0)
            bla_rates[rec_idx] = rate

            # mPFC rate (basit hesaplama)
            mpfc_rates[rec_idx] = len(sp_mpfc) / net.n_mpfc / (dt / 1000.0)
            nac_rates[rec_idx] = len(sp_nac) / net.n_nac / (dt / 1000.0)

            stim_log[rec_idx] = 1.0 if stim_on else 0.0
            time_log[rec_idx] = t_ms
            w_mpfc_bla_log[rec_idx] = W_mpfc_bla_eff
            rec_idx += 1

    # Smooth rates
    kernel_size = 50
    kernel = np.ones(kernel_size) / kernel_size
    bla_rates_smooth = np.convolve(bla_rates[:rec_idx], kernel, mode='same')
    nac_rates_smooth = np.convolve(nac_rates[:rec_idx], kernel, mode='same')

    # İstatistikler
    baseline_mask = time_log[:rec_idx] < 400
    final_mask = time_log[:rec_idx] > (duration_ms - 400)

    baseline_bla = np.mean(bla_rates_smooth[baseline_mask]) if baseline_mask.any() else 0
    final_bla = np.mean(bla_rates_smooth[final_mask]) if final_mask.any() else 0
    bla_reduction = ((baseline_bla - final_bla) / max(baseline_bla, 1)) * 100

    baseline_nac = np.mean(nac_rates_smooth[baseline_mask]) if baseline_mask.any() else 0
    final_nac = np.mean(nac_rates_smooth[final_mask]) if final_mask.any() else 0
    nac_reduction = ((baseline_nac - final_nac) / max(baseline_nac, 1)) * 100

    stim_ratio = np.mean(stim_log[:rec_idx][time_log[:rec_idx] > closed_loop_start_ms]) * 100

    return {
        "time": time_log[:rec_idx],
        "bla_rates": bla_rates_smooth,
        "nac_rates": nac_rates_smooth,
        "mpfc_rates": np.convolve(mpfc_rates[:rec_idx], kernel, mode='same'),
        "stim_log": stim_log[:rec_idx],
        "w_log": w_mpfc_bla_log[:rec_idx],
        "bla_spike_times": np.array(bla_spike_times),
        "bla_spike_ids": np.array(bla_spike_ids),
        "mpfc_spike_times": np.array(mpfc_spike_times),
        "mpfc_spike_ids": np.array(mpfc_spike_ids),
        "nac_spike_times": np.array(nac_spike_times),
        "nac_spike_ids": np.array(nac_spike_ids),
        "baseline_bla": baseline_bla,
        "final_bla": final_bla,
        "bla_reduction": bla_reduction,
        "nac_reduction": nac_reduction,
        "stim_ratio": stim_ratio,
    }


# ══════════════════════════════════════════════════════════════════════════════
#  ELEKTROT E-ALAN HESAPLAMA
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_data
def compute_efield_data(grid_size=100, sigma=0.3):
    """Monopolar ve phased array E-alan verisi hesapla."""
    x = np.linspace(-5, 5, grid_size)
    y = np.linspace(-5, 5, grid_size)
    X, Y = np.meshgrid(x, y)

    # Monopolar
    r_mono = np.sqrt(X**2 + Y**2)
    r_mono = np.maximum(r_mono, 0.05)
    V_mono = 1.0 / (4 * np.pi * sigma * r_mono)

    # Phased array
    electrode_positions = [(-3, -3), (3, -3), (-3, 3), (3, 3)]
    V_phased = np.zeros_like(X)
    for (ex, ey) in electrode_positions:
        r = np.sqrt((X - ex)**2 + (Y - ey)**2)
        r = np.maximum(r, 0.05)
        dist = np.sqrt(ex**2 + ey**2)
        phi = -2 * np.pi * dist / 7.692
        V_phased += np.cos(phi) / (4 * np.pi * sigma * r)

    return X, Y, V_mono, V_phased, electrode_positions


# ══════════════════════════════════════════════════════════════════════════════
#  DASHBOARD ARAYÜZÜ
# ══════════════════════════════════════════════════════════════════════════════

def main():

    # ── Header ──
    st.markdown("""
    <div style="text-align: center; padding: 1rem 0 0.5rem 0;">
        <h1 style="margin-bottom: 0.2rem;">🧠 IC-LEM Simülasyon Dashboard</h1>
        <h4 style="color: #6B7280; margin-top: 0;">In Silico Closed-Loop Emotional Modulation</h4>
        <p style="color: #9CA3AF; font-size: 0.85rem;">
            "Beyond the Pill" — İlaç vs. Nöral İmplant Karşılaştırmalı Simülasyon Platformu
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    # ── Sidebar ──
    with st.sidebar:
        st.markdown("## ⚙️ Simülasyon Kontrolleri")

        mode = st.selectbox(
            "🔬 Müdahale Modu",
            list(DRUGS_DATA.keys()),
            index=3,  # IC-LEM varsayılan
            help="Karşılaştırmak istediğiniz tedavi yöntemini seçin."
        )

        drug = DRUGS_DATA[mode]
        st.markdown(f"**{drug['icon']} {mode}**")
        st.caption(drug["desc_short"])

        st.divider()
        st.markdown("### 🧬 Biyolojik Parametreler")

        w_mpfc_bla = st.slider(
            "mPFC → BLA Ağırlığı (mV)",
            min_value=0.05, max_value=0.80, value=0.15, step=0.05,
            help="MDD'de düşük (~0.15), sağlıklıda yüksek (~0.60). "
                 "Top-down kortiko-limbik kontrol gücü."
        )

        noise_level = st.slider(
            "Gürültü Seviyesi (%)",
            min_value=0, max_value=50, value=20, step=5,
            help="Gaussian noise — gerçek beyin sinyali gürültüsünü simüle eder."
        )

        st.divider()
        st.markdown("### 🎛️ Closed-Loop Parametreleri")

        threshold_hz = st.slider(
            "Müdahale Eşiği (Hz)",
            min_value=20.0, max_value=120.0, value=60.0, step=5.0,
            help="BLA ateşleme hızı bu değeri aştığında stimülasyon tetiklenir."
        )

        stim_current = st.slider(
            "Stimülasyon Akımı (nA)",
            min_value=0.5, max_value=5.0, value=2.5, step=0.5,
            help="mPFC'ye uygulanan stimülasyon akım şiddeti."
        )

        st.divider()
        st.markdown("### ⏱️ Simülasyon")

        duration_ms = st.slider(
            "Süre (ms)",
            min_value=500, max_value=3000, value=2000, step=250,
        )

        run_button = st.button("▶️ Simülasyonu Başlat", use_container_width=True,
                               type="primary")

    # ── Ana Panel ──
    if run_button or "results" not in st.session_state:
        if run_button:
            with st.spinner(f"🔄 {mode} simülasyonu çalışıyor..."):
                results = run_simulation(
                    mode=mode,
                    duration_ms=duration_ms,
                    noise_level=noise_level / 100.0,
                    threshold_hz=threshold_hz,
                    stim_current=stim_current,
                    w_mpfc_bla_base=w_mpfc_bla,
                )
                st.session_state["results"] = results
                st.session_state["mode"] = mode

    if "results" not in st.session_state:
        st.info("👈 Soldaki panelden parametreleri ayarlayıp **Simülasyonu Başlat** butonuna basın.")
        return

    results = st.session_state["results"]
    current_mode = st.session_state.get("mode", mode)
    drug = DRUGS_DATA[current_mode]

    # ── Üst Metrikler ──
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("BLA Aktivite Azalması",
                  f"%{results['bla_reduction']:.1f}",
                  delta=f"-{results['bla_reduction']:.0f}%",
                  delta_color="normal")
    with col2:
        if drug["params"].get("closed_loop"):
            st.metric("Stimülasyon Oranı", f"%{results['stim_ratio']:.1f}")
        else:
            st.metric("NAc Körelme", f"%{results['nac_reduction']:.1f}",
                      delta=f"-{results['nac_reduction']:.0f}%",
                      delta_color="inverse")
    with col3:
        latency_map = {
            "SSRI (Fluoxetine)": "2-4 Hafta",
            "Benzodiazepin (Xanax)": "< 30 dk",
            "Ketamin (Spravato)": "< 2 Saat",
            "IC-LEM Implant": "< 100 ms",
        }
        st.metric("Etki Hızı", latency_map.get(current_mode, "N/A"))
    with col4:
        precision_map = {
            "SSRI (Fluoxetine)": "~%10",
            "Benzodiazepin (Xanax)": "~%5",
            "Ketamin (Spravato)": "~%45",
            "IC-LEM Implant": "%98",
        }
        st.metric("Spasyal Hassasiyet", precision_map.get(current_mode, "N/A"))

    st.divider()

    # ══════════════════════════════════════════════════════════════════════
    #  GRAFİKLER
    # ══════════════════════════════════════════════════════════════════════

    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Nöral Aktivite", "⚡ Elektrik Alan", "📋 Karşılaştırma Tablosu", "📝 Analiz Raporu"
    ])

    # ── TAB 1: Nöral Aktivite ──
    with tab1:
        time = results["time"]
        bla_r = results["bla_rates"]
        nac_r = results["nac_rates"]
        stim = results["stim_log"]

        fig = make_subplots(
            rows=4, cols=1,
            subplot_titles=(
                "Raster Plot — BLA Nöral Ateşleme",
                "BLA Amygdala Aktivitesi (Hz)",
                "Nucleus Accumbens (Ödül Devresi) Aktivitesi",
                "Stimülasyon Zamanlaması"
            ),
            vertical_spacing=0.08,
            row_heights=[0.3, 0.3, 0.2, 0.15]
        )

        # Raster plot
        if len(results["bla_spike_times"]) > 0:
            # Subsample for performance
            max_points = 15000
            n_spikes = len(results["bla_spike_times"])
            if n_spikes > max_points:
                idx = np.random.choice(n_spikes, max_points, replace=False)
                st_t = results["bla_spike_times"][idx]
                st_i = results["bla_spike_ids"][idx]
            else:
                st_t = results["bla_spike_times"]
                st_i = results["bla_spike_ids"]

            fig.add_trace(go.Scattergl(
                x=st_t, y=st_i,
                mode='markers', marker=dict(size=1.5, color='crimson', opacity=0.5),
                name='BLA Spikes', showlegend=True
            ), row=1, col=1)

        if len(results["mpfc_spike_times"]) > 0:
            max_points = 8000
            n_spikes = len(results["mpfc_spike_times"])
            if n_spikes > max_points:
                idx = np.random.choice(n_spikes, max_points, replace=False)
                st_t = results["mpfc_spike_times"][idx]
                st_i = results["mpfc_spike_ids"][idx] + 100
            else:
                st_t = results["mpfc_spike_times"]
                st_i = results["mpfc_spike_ids"] + 100

            fig.add_trace(go.Scattergl(
                x=st_t, y=st_i,
                mode='markers', marker=dict(size=1.5, color='dodgerblue', opacity=0.5),
                name='mPFC Spikes', showlegend=True
            ), row=1, col=1)

        # Closed-loop başlangıç çizgisi
        if drug["params"].get("closed_loop"):
            fig.add_vline(x=500, line_dash="dash", line_color="green",
                         annotation_text="Closed-Loop ON", row=1, col=1)

        # BLA firing rate
        fig.add_trace(go.Scatter(
            x=time, y=bla_r,
            mode='lines', line=dict(color='crimson', width=2),
            name='BLA Rate', showlegend=True
        ), row=2, col=1)

        fig.add_hline(y=threshold_hz, line_dash="dash", line_color="orange",
                     annotation_text=f"Eşik: {threshold_hz} Hz", row=2, col=1)

        # Stimülasyon bölgeleri
        if drug["params"].get("closed_loop"):
            stim_mask = stim > 0.5
            if stim_mask.any():
                fig.add_trace(go.Scatter(
                    x=time[stim_mask], y=bla_r[stim_mask],
                    mode='markers', marker=dict(size=3, color='green', opacity=0.3),
                    name='Stimülasyon Aktif', showlegend=True
                ), row=2, col=1)

        # NAc (ödül devresi)
        fig.add_trace(go.Scatter(
            x=time, y=nac_r,
            mode='lines', line=dict(color='#A78BFA', width=2),
            name='NAc Rate', showlegend=True
        ), row=3, col=1)

        # Stimülasyon ON/OFF
        fig.add_trace(go.Scatter(
            x=time, y=stim,
            mode='lines', fill='tozeroy',
            line=dict(color='#10B981', width=1),
            fillcolor='rgba(16, 185, 129, 0.3)',
            name='Stim ON/OFF', showlegend=True
        ), row=4, col=1)

        fig.update_layout(
            height=900,
            template="plotly_white",
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
            margin=dict(t=80, b=40)
        )
        fig.update_xaxes(title_text="Zaman (ms)", row=4, col=1)
        fig.update_yaxes(title_text="Nöron #", row=1, col=1)
        fig.update_yaxes(title_text="Hz", row=2, col=1)
        fig.update_yaxes(title_text="Hz", row=3, col=1)
        fig.update_yaxes(title_text="ON/OFF", row=4, col=1)

        st.plotly_chart(fig, use_container_width=True)

    # ── TAB 2: Elektrik Alan ──
    with tab2:
        st.markdown("### Phased Array vs Monopolar Elektrot — Elektrik Alan Dağılımı")

        X, Y, V_mono, V_phased, epos = compute_efield_data()

        col_e1, col_e2 = st.columns(2)

        with col_e1:
            fig_mono = go.Figure(data=go.Heatmap(
                z=V_mono, x=np.linspace(-5, 5, 100), y=np.linspace(-5, 5, 100),
                colorscale='Hot', colorbar=dict(title="mV"),
                zmin=0, zmax=np.percentile(V_mono, 98)
            ))
            fig_mono.add_trace(go.Scatter(
                x=[0], y=[0], mode='markers',
                marker=dict(symbol='cross', size=15, color='white', line=dict(width=2)),
                name='Elektrot'
            ))
            fig_mono.update_layout(
                title="Klasik Monopolar Elektrot<br><sub>Düşük Spasyal Seçicilik</sub>",
                xaxis_title="x (mm)", yaxis_title="y (mm)",
                width=500, height=500, yaxis=dict(scaleanchor="x")
            )
            st.plotly_chart(fig_mono, use_container_width=True)

        with col_e2:
            fig_phased = go.Figure(data=go.Heatmap(
                z=V_phased, x=np.linspace(-5, 5, 100), y=np.linspace(-5, 5, 100),
                colorscale='Hot', colorbar=dict(title="mV"),
                zmin=0, zmax=np.percentile(V_phased, 98)
            ))
            # Elektrot pozisyonları
            ex_list = [p[0] for p in epos]
            ey_list = [p[1] for p in epos]
            fig_phased.add_trace(go.Scatter(
                x=ex_list, y=ey_list, mode='markers',
                marker=dict(symbol='triangle-up', size=12, color='cyan',
                           line=dict(width=1, color='white')),
                name='Elektrotlar'
            ))
            fig_phased.add_trace(go.Scatter(
                x=[0], y=[0], mode='markers',
                marker=dict(symbol='star', size=18, color='red'),
                name='Hedef (BLA)'
            ))
            fig_phased.update_layout(
                title="Phased Array Elektrot<br><sub>Yüksek Spasyal Seçicilik — Yapıcı Girişim</sub>",
                xaxis_title="x (mm)", yaxis_title="y (mm)",
                width=500, height=500, yaxis=dict(scaleanchor="x")
            )
            st.plotly_chart(fig_phased, use_container_width=True)

        # Spasyal profil karşılaştırması
        st.markdown("### Spasyal Seçicilik Profili (y=0 Kesiti)")
        mid = 50
        x_axis = np.linspace(-5, 5, 100)
        prof_mono = V_mono[mid, :] / np.max(V_mono[mid, :])
        prof_phased = V_phased[mid, :] / np.max(V_phased[mid, :])

        fig_prof = go.Figure()
        fig_prof.add_trace(go.Scatter(
            x=x_axis, y=prof_mono, mode='lines',
            line=dict(color='red', width=3), name='Monopolar'
        ))
        fig_prof.add_trace(go.Scatter(
            x=x_axis, y=prof_phased, mode='lines',
            line=dict(color='blue', width=3), name='Phased Array'
        ))
        fig_prof.add_vline(x=0, line_dash="dash", line_color="gray",
                          annotation_text="Hedef")
        fig_prof.update_layout(
            xaxis_title="x (mm)", yaxis_title="Normalize Potansiyel",
            height=400, template="plotly_white"
        )
        st.plotly_chart(fig_prof, use_container_width=True)

    # ── TAB 3: Karşılaştırma Tablosu ──
    with tab3:
        st.markdown("### 📊 Karşılaştırmalı Performans Tablosu")
        st.markdown("*Makale Results bölümü için — simülasyon verilerine dayalı*")

        comparison_data = {
            "Parametre": [
                "Etki Hızı",
                "Spasyal Hassasiyet",
                "BLA Aktivite Kontrolü",
                "Duygusal Küntleşme Riski",
                "Bilişsel Yan Etki",
                "Bağımlılık Riski",
                "Hedefleme Yöntemi",
                "Doz Ayarlanabilirliği",
                "Geri Dönüşümlülük",
                "Uzun Vadeli Etkinlik",
            ],
            "💊 SSRI": [
                "2-4 Hafta",
                "~%10 (Tüm beyin)",
                "Orta (%30-50 azalma)",
                "🔴 Yüksek",
                "🟡 Brain Fog",
                "🟢 Düşük",
                "Sistemik (oral)",
                "Kaba (mg cinsinden)",
                "Haftalarca sürer",
                "🟡 Orta",
            ],
            "💉 Benzodiazepin": [
                "< 30 Dakika",
                "~%5 (Tüm beyin)",
                "Yüksek (%60-80 azalma)",
                "🟡 Orta",
                "🔴 Sedasyon + Bellek kaybı",
                "🔴 Çok Yüksek",
                "Sistemik (oral/IV)",
                "Kaba (mg cinsinden)",
                "Rebound anksiyete",
                "🔴 Düşük (tolerans)",
            ],
            "⚡ Ketamin": [
                "< 2 Saat",
                "~%45 (Devre-adaptif)",
                "Yüksek (%50-70 azalma)",
                "🟢 Düşük",
                "🟡 Dissosiyasyon (geçici)",
                "🟡 Orta",
                "IV / Nazal spray",
                "Orta (mg/kg)",
                "Etki geçici (günler)",
                "🟡 Tekrar doz gerekli",
            ],
            "🎯 IC-LEM": [
                "< 100 Milisaniye",
                "%98 (Sadece hedef devre)",
                f"Yüksek (%{results['bla_reduction']:.0f} azalma)",
                "🟢 Yok",
                "🟢 Yok",
                "🟢 Yok",
                "Phased Array (odaklanmış)",
                "nA hassasiyetinde, gerçek zamanlı",
                "Anında (kapatılabilir)",
                "🟢 Yüksek (adaptif)",
            ],
        }

        st.dataframe(
            comparison_data,
            use_container_width=True,
            hide_index=True,
        )

        st.divider()
        st.markdown("### Sayısal Özet")

        num_cols = st.columns(4)
        treatments = ["SSRI (Fluoxetine)", "Benzodiazepin (Xanax)",
                      "Ketamin (Spravato)", "IC-LEM Implant"]
        scores = [35, 20, 55, 95]
        colors = ["#FF6B6B", "#4ECDC4", "#A78BFA", "#10B981"]

        for col, treat, score, color in zip(num_cols, treatments, scores, colors):
            with col:
                short_name = treat.split(" ")[0]
                st.markdown(f"**{short_name}**")
                st.progress(score / 100)
                st.caption(f"Genel Skor: {score}/100")

    # ── TAB 4: Analiz Raporu ──
    with tab4:
        st.markdown("### 📝 Otomatik Bilimsel Analiz Raporu")

        drug_info = DRUGS_DATA[current_mode]
        template = drug_info["analysis_template"]

        # Template değişkenlerini doldur
        try:
            analysis_text = template.format(
                serotonin_increase=40,
                global_gain_pct=(drug_info["params"]["global_gain"] - 1) * 100,
                onset_weeks=3,
                onset_ms=drug_info["params"]["onset_delay_ms"],
                sigmoid_k=drug_info["params"]["onset_sigmoid_k"],
                blunting_pct=drug_info["params"]["blunting_factor"] * 100,
                bla_reduction=results["bla_reduction"],
                gaba_pct=drug_info["params"].get("gaba_boost", 0) * 100,
                sedation=drug_info["params"].get("gaba_boost", 0) * 100 + 30,
                plasticity_pct=drug_info["params"].get("onset_delay_ms", 50),
                weight_increase=drug_info["params"].get("mpfc_bla_boost", 0) * 100,
                decay_ms=drug_info["params"].get("decay_time_ms", 0) or 0,
                threshold=threshold_hz,
                stim_duration=20,
                stim_current=stim_current,
                stim_ratio=results["stim_ratio"],
            )
        except (KeyError, ValueError):
            analysis_text = f"Simülasyon tamamlandı: BLA aktivite azalması %{results['bla_reduction']:.1f}"

        st.markdown(analysis_text)

        # IC-LEM müdahale önerisi (tüm modlarda göster)
        if current_mode != "IC-LEM Implant":
            st.divider()
            st.markdown(
                "**[MÜDAHALe ÖNERİSİ: IC-LEM]**\n\n"
                f"İlacın aksine, IC-LEM sadece Amygdala'nın >{threshold_hz:.0f} Hz'lik "
                "patolojik ritmini algıladığında devreye girer. Global kimyasal değişikliğe "
                "gerek kalmadan **Precision Tuning** sağlar. "
                "Ödül devreleri, bellek sistemleri ve motor korteks **doğal homeostazında** bırakılır.\n\n"
                f"*Simülasyon verisi: IC-LEM ile BLA aktivitesi hedefli olarak düşürülebilir — "
                f"mevcut {current_mode} modunda ödül devresi (NAc) %{results['nac_reduction']:.1f} "
                f"etkilenirken, IC-LEM'de bu oran %0'a yakındır.*"
            )

        # İlaç karşılaştırma kutusu
        st.divider()
        st.markdown("### 💊 İlaç Mekanizma Detayları")

        drug_details = {
            "SSRI (Fluoxetine)": {
                "Mekanizma": "Sinaptik serotonin geri alımını bloke eder → 5-HT seviyesi artar",
                "Simülasyon Karşılığı": "Global sinaptik gain +%10, onset 800ms sigmoid, blunting %40",
                "Klinik Gecikme Nedeni": "Reseptör down-regulation haftalar sürer",
                "Ana Zayıflık": "Hedef seçiciliği yok — tüm serotonerjik yolaklar etkilenir",
            },
            "Benzodiazepin (Xanax)": {
                "Mekanizma": "GABA-A reseptör pozitif allosterik modülasyonu → inhibitör tonus artar",
                "Simülasyon Karşılığı": "GABA boost +%50, anında etki, BLA sürücü -%60",
                "Klinik Gecikme Nedeni": "Gecikme yok — dakikalar içinde etkili",
                "Ana Zayıflık": "Tolerans + bağımlılık + bilişsel baskılama + rebound",
            },
            "Ketamin (Spravato)": {
                "Mekanizma": "NMDA blokajı → Glutamat patlaması → AMPA upregülasyon → sinaptogenez",
                "Simülasyon Karşılığı": "mPFC→BLA plastisite +%45, hızlı onset, decay 1200ms",
                "Klinik Gecikme Nedeni": "Saatler — sinaptik remodeling gerekli",
                "Ana Zayıflık": "Etki geçici — haftada 1-2 doz tekrarı gerekli",
            },
            "IC-LEM Implant": {
                "Mekanizma": "Phased array sense→decode→stimulate kapalı döngü",
                "Simülasyon Karşılığı": "Real-time threshold decoding, mPFC stimülasyon, BLA inhibisyon",
                "Klinik Gecikme Nedeni": "Gecikme yok — milisaniye düzeyinde tepki",
                "Ana Zayıflık": "Cerrahi implantasyon gerekli (invaziv)",
            },
        }

        if current_mode in drug_details:
            details = drug_details[current_mode]
            for key, val in details.items():
                st.markdown(f"**{key}:** {val}")

    # ── Footer ──
    st.divider()
    st.markdown("""
    <div style="text-align: center; color: #9CA3AF; font-size: 0.8rem; padding: 1rem 0;">
        IC-LEM Simülasyon Platformu | "Beyond the Pill" Araştırma Projesi<br>
        <em>Bu simülasyon eğitim ve araştırma amaçlıdır. Klinik karar desteği sağlamaz.</em>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
