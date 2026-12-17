import streamlit as st
from config import NAV_ITEMS
from components import cards

def render(page: str):
    label, phase = next((l, p) for k, l, _, p in NAV_ITEMS if k == page)
    cards.card(label, f"This page is not built yet. It is scheduled for Phase {phase}.")
