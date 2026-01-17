import streamlit as st

# Test the problematic section
selected_state = "Maharashtra"
selected_district = "All"

if selected_state != "All":
    if selected_district != "All":
        selected_pincode = st.selectbox("PIN Code", ["All", "400001"])
    else:
        selected_pincode = "All"
else:
    selected_district = "All"
    selected_pincode = "All"

st.write(f"State: {selected_state}, District: {selected_district}, PIN: {selected_pincode}")