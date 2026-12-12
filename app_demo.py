from __future__ import annotations

import io
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import soundfile as sf
import streamlit as st

PROJECT_DIR = Path(__file__).resolve().parent
MATLAB_DIR = PROJECT_DIR / "matlab"
MODEL_FILE = PROJECT_DIR / "models" / "trained_gmm_models.mat"

MATLAB_EXE = Path(r"C:\Program Files\MATLAB\R2026a\bin\matlab.exe")


def matlab_quote(value: str | Path) -> str:
    """Quote a Windows path safely as a MATLAB character vector."""
    return "'" + str(value).replace("'", "''") + "'"


def run_matlab_prediction(audio_path: Path) -> dict:
    if not MATLAB_EXE.is_file():
        raise FileNotFoundError(
            f"MATLAB executable was not found: {MATLAB_EXE}\n"
            "Update MATLAB_EXE near the top of app_demo.py if MATLAB is installed elsewhere."
        )

    command_text = (
        f"addpath({matlab_quote(MATLAB_DIR)}); "
        f"r = predict_audio({matlab_quote(audio_path)}, {matlab_quote(MODEL_FILE)}); "
        "fprintf('PREDICTION_RESULT|%s|%.15g|%.15g|%.15g|%d|%d\\n', "
        "r.label, r.score, r.llk_genuine, r.llk_spoof, r.frames, r.sample_rate);"
    )

    completed = subprocess.run(
        [str(MATLAB_EXE), "-batch", command_text],
        capture_output=True,
        text=True,
        timeout=600,
        cwd=str(PROJECT_DIR),
    )

    output = (completed.stdout or "") + "\n" + (completed.stderr or "")
    match = re.search(
        r"PREDICTION_RESULT\|([A-Z]+)\|([-+0-9.eE]+)\|([-+0-9.eE]+)\|"
        r"([-+0-9.eE]+)\|(\d+)\|(\d+)",
        output,
    )

    if completed.returncode != 0 or not match:
        raise RuntimeError(
            "MATLAB prediction did not complete successfully.\n\n"
            + output[-7000:]
        )

    return {
        "label": match.group(1),
        "score": float(match.group(2)),
        "llk_genuine": float(match.group(3)),
        "llk_spoof": float(match.group(4)),
        "frames": int(match.group(5)),
        "sample_rate": int(match.group(6)),
        "matlab_output": output,
    }


st.set_page_config(
    page_title="Speech Forensics",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=DM+Sans:wght@400;500;600;700&display=swap');
    .stApp {background:#0c0d10;color:#e9e9ed;font-family:'DM Sans',sans-serif;}
    .block-container {max-width:1250px;padding-top:2rem;}
    header, footer {visibility:hidden;}
    .brand {color:#b7a4e8;font-family:'DM Mono',monospace;font-size:12px;letter-spacing:4px;}
    .hero {font-size:48px;line-height:1.1;font-weight:600;letter-spacing:-2px;margin-top:25px;}
    .muted {color:#85858f;font-size:14px;}
    .panel {background:#15161b;border:1px solid #292a32;border-radius:13px;padding:23px;}
    .metric {background:#191a20;border:1px solid #2b2c35;border-radius:10px;padding:17px;}
    .metric-label {color:#92929d;font-size:11px;letter-spacing:1.5px;text-transform:uppercase;}
    .metric-value {font-size:23px;margin-top:8px;font-weight:600;}
    div[data-testid="stFileUploader"] {background:#15161b;border:1px dashed #555064;border-radius:12px;padding:20px;}
    .stButton>button {background:#b7a4e8;color:#17131f;border:none;border-radius:7px;font-weight:600;width:100%;height:45px;}
    .stButton>button:hover {background:#c9b9f0;color:#17131f;}
    hr {border-color:#292a32;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="brand">◈ &nbsp; SPEECH FORENSICS</div>', unsafe_allow_html=True)
st.markdown('<div class="hero">Listen beyond<br>what you hear.</div>', unsafe_allow_html=True)
st.markdown(
    '<p class="muted">An audio authenticity workspace for replay-spoof examination.</p>',
    unsafe_allow_html=True,
)
st.write("")

model_ready = MODEL_FILE.is_file()

left, right = st.columns([1.35, 0.85], gap="large")

with left:
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown("### Audio examination")
    st.markdown('<p class="muted">Upload a WAV recording for analysis.</p>', unsafe_allow_html=True)

    uploaded = st.file_uploader(
        "Choose a WAV recording",
        type=["wav"],
        label_visibility="collapsed",
    )

    if uploaded is not None:
        audio_bytes = uploaded.getvalue()
        st.audio(audio_bytes, format="audio/wav")

        try:
            audio, sr = sf.read(io.BytesIO(audio_bytes), dtype="float64", always_2d=False)
            display_audio = np.mean(audio, axis=1) if np.ndim(audio) > 1 else audio
            if display_audio.size == 0:
                raise ValueError("The uploaded recording is empty.")

            duration = len(display_audio) / sr
            peak = float(np.max(np.abs(display_audio)))
            rms = float(np.sqrt(np.mean(display_audio ** 2)))

            st.markdown("---")
            st.markdown("#### Waveform")
            step = max(1, len(display_audio) // 5000)
            waveform = display_audio[::step]
            times = np.arange(len(waveform)) * step / sr

            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=times,
                    y=waveform,
                    mode="lines",
                    line=dict(color="#b7a4e8", width=1),
                    fill="tozeroy",
                    fillcolor="rgba(183,164,232,0.09)",
                )
            )
            fig.update_layout(
                height=220,
                margin=dict(l=0, r=0, t=10, b=10),
                paper_bgcolor="#15161b",
                plot_bgcolor="#15161b",
                xaxis=dict(showgrid=False, title="Time (seconds)", color="#777783"),
                yaxis=dict(showgrid=True, gridcolor="#292a32", color="#777783"),
                showlegend=False,
            )
            st.plotly_chart(fig, use_container_width=True)

            a, b, c = st.columns(3)
            for col, label, value in [
                (a, "Duration", f"{duration:.2f} s"),
                (b, "Sample rate", f"{sr:,} Hz"),
                (c, "Peak amplitude", f"{peak:.4f}"),
            ]:
                with col:
                    st.markdown(
                        f'<div class="metric"><div class="metric-label">{label}</div>'
                        f'<div class="metric-value">{value}</div></div>',
                        unsafe_allow_html=True,
                    )

            st.caption(f"RMS amplitude: {rms:.6f}")

        except Exception as exc:
            st.error(f"Could not read this WAV file: {exc}")
            uploaded = None

    else:
        st.markdown(
            """
            <div style="padding:35px 10px;text-align:center;color:#777783">
            <div style="font-size:35px">⌁</div>
            <p>Audio preview will appear here</p>
            <small>WAV</small>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("</div>", unsafe_allow_html=True)

with right:
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown("### Analysis")
    st.markdown('<p class="muted">CQCC + mean-absolute TKEO + dual GMM</p>', unsafe_allow_html=True)
    st.markdown("---")

    st.markdown("**01 · Input validation**")
    st.markdown('<span style="color:#b7a4e8">●</span> WAV upload', unsafe_allow_html=True)

    st.markdown("**02 · Feature extraction**")
    st.markdown('<span style="color:#b7a4e8">●</span> 90 CQCC + 1 TKEO feature', unsafe_allow_html=True)

    st.markdown("**03 · Classification**")
    if model_ready:
        st.markdown('<span style="color:#b7a4e8">●</span> Genuine / Spoof GMMs ready', unsafe_allow_html=True)
    else:
        st.markdown('<span style="color:#d8a85c">●</span> GMM models not trained yet', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("#### Detection result")

    if not model_ready:
        st.warning(
            "The trained GMM model file is not present yet. "
            "Run check_setup.m, then train_models.m before attempting classification."
        )
        st.markdown(
            """
            <div style="background:#191a20;border:1px solid #34313f;border-radius:10px;
            padding:24px;text-align:center">
            <div style="font-size:12px;letter-spacing:2px;color:#92929d">CLASSIFICATION</div>
            <div style="font-size:25px;margin:12px 0;color:#b7a4e8">Awaiting model</div>
            <div style="font-size:12px;color:#777783">No prediction has been made</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    elif uploaded is not None:
        if st.button("Run authenticity analysis"):
            with st.spinner("Extracting features and comparing GMM likelihoods in MATLAB..."):
                try:
                    with tempfile.TemporaryDirectory() as temp_dir:
                        audio_path = Path(temp_dir) / "uploaded_recording.wav"
                        audio_path.write_bytes(uploaded.getvalue())
                        result = run_matlab_prediction(audio_path)

                    st.session_state["last_result"] = result
                    st.session_state["last_filename"] = uploaded.name
                except Exception as exc:
                    st.error(str(exc))

        result = st.session_state.get("last_result")
        if result and st.session_state.get("last_filename") == uploaded.name:
            if result["label"] == "GENUINE":
                st.success("Classification: GENUINE")
            else:
                st.error("Classification: SPOOF")

            st.metric("Log-likelihood difference", f'{result["score"]:.6f}')
            st.write(f'Genuine mean log-likelihood: `{result["llk_genuine"]:.6f}`')
            st.write(f'Spoof mean log-likelihood: `{result["llk_spoof"]:.6f}`')
            st.caption(
                f'{result["frames"]} feature frames · {result["sample_rate"]:,} Hz'
            )
            st.caption(
                "The displayed score is LLK(genuine) − LLK(spoof), not a probability."
            )
    else:
        st.info("Upload a WAV recording to enable classification.")

    st.markdown("</div>", unsafe_allow_html=True)

st.write("")
st.markdown("---")
st.markdown(
    '<div class="muted" style="text-align:center">'
    "SPEECH FORENSICS &nbsp; · &nbsp; AUDIO AUTHENTICITY RESEARCH"
    "</div>",
    unsafe_allow_html=True,
)
