import streamlit as st

st.title("Note Recognition Review")
st.write("Review the notes recognised from the audio before complexity analysis.")
st.info("Recognition results will appear here after the analysis module is connected.")
st.caption("When available, results can include note, start time, duration, confidence and MIDI comparison.")

audio_name = st.session_state.get("audio_filename")
midi_name = st.session_state.get("midi_filename")

if audio_name:
    st.success(f"Audio received: {audio_name}")
else:
    st.warning("No audio file received. Start from the upload page.")

if midi_name:
    st.info(f"MIDI reference received: {midi_name}")
else:
    st.caption("No MIDI referene uploaded; MIDI comparison will be unavailable.")