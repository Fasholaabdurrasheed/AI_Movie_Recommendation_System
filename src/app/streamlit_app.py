# src/app/streamlit_app.py
import streamlit as st
import requests

API_BASE = 'http://localhost:8000'

st.title('AI Movie Recommendation — Demo')

choice = st.selectbox('Choose demo', ['Popular', 'Similar to Movie', 'Hybrid for User'])

if choice == 'Popular':
    k = st.slider('Top K', 5, 50, 10)
    if st.button('Get Popular'):
        resp = requests.get(f'{API_BASE}/recommend/popular?k={k}').json()
        for r in resp:
            st.write(f"{r['title']} — score: {r.get('wr', r.get('score', ''))}")

elif choice == 'Similar to Movie':
    movie_id = st.number_input('Movie ID', min_value=1, value=1)
    k = st.slider('Top K', 5, 50, 10)
    if st.button('Get Similar'):
        resp = requests.get(f'{API_BASE}/recommend/similar/{movie_id}?k={k}').json()
        for r in resp:
            st.write(f"{r['title']} — score: {r.get('score', '')}")

else:
    user_id = st.number_input('User ID', min_value=1, value=1)
    k = st.slider('Top K', 5, 50, 10)
    if st.button('Get Hybrid'):
        resp = requests.get(f'{API_BASE}/recommend/hybrid/{user_id}?k={k}').json()
        for r in resp:
            st.write(f"{r['title']} — score: {r.get('score', '')}")