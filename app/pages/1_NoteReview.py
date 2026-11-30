import streamlit as st
from app.audio_analysis import load_audio_bytes

st.title("Note Recognition Review")
st.write("Review the notes recognised from the audio before complexity analysis.")
st.info("Recognition results will appear here after the analysis module is connected.")
st.caption("When available, results can include note, start time, duration, confidence and MIDI comparison.")

audio_name = st.session_state.get("audio_filename")
audio_bytes = st.session_state.get("audio_bytes")

if audio_bytes is None:
    st.warning("No audio file received. Start from the upload page.")
    st,stop()

audio_name = st.session_state.get("audio_filename")
audio, sample_rate = load_audio_bytes(audio_bytes)
duration_seconds = len(audio) / sample_rate

if audio_name:
    st.success(f"Audio loaded: {audio_name} Hz")

st.write(f"Sample rate: {sample_rate} Hz")
st.write(f"Duration: {duration_seconds:.2f} seconds")
st.audio(audio, sample_rate=sample_rate)

midi_name = st.session_state.get("midi_filename")

if midi_name:
    st.info(f"MIDI reference received: {midi_name}. Comparison pending.")
else:
    st.caption("No MIDI reference uploaded.")
