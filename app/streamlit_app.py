import streamlit as st

st.set_page_config(
    page_title="Movie Complexity Score Analysis Tool",
    page_icon="🎼",
    layout="wide",
)
st.title("Movie Score Complexity Analysis Tool")
st.write("Upload a Movie Score (WAV or MP3) or a MIDI File for Verification.")
audio_file = st.file_uploader("Soundtrack Audio", type=["wav","mp3"])
midi_file = st.file_uploader("MIDI File", type=["mid", "midi"])

if audio_file is not None:
    st.success(f"Audio selected: {audio_file.name}")

if midi_file is not None:
    st.success(f"MIDI selected: {midi_file.name}")

if st.button("Start Analysis", type="primary"):
    if audio_file is None:
        st.error("Please upload a WAV or MP3 file first.")
    else:
        st.session_state["audio_bytes"] = audio_file.getvalue()
        st.session_state["audio_filename"] = audio_file.name

        st.session_state["midi_bytes"] = (
            midi_file.getvalue() if midi_file is not None else NotImplemented
        )
        st.session_state["midi_filename"] = (
            midi_file.name if midi_file is not None else None
        )

        st.switch_page("pages/1_NoteReview.py")