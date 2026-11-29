import streamlit as st

st.title("Complexity Analysis Dashboard")
st.write("Dashboard that shows the Musical Complexity Score and the Melodic, Harmonic, and Rhythmic Complexities of the score.")
st.info("Scores will appear here after the analysis calculations are connected.")

overall, melodic, harmonic, rhythmic = st.columns(4)

overall.metric("Overall Complexity", None)
melodic.metric("Melodic Complexity", None)
harmonic.metric("Harmonic Complexity", None)
rhythmic.metric("Rhythmic Complexity", None)