"""WebRTC ICE server configuration (STUN by default, optional TURN via secrets).

STUN lets the browser and the server discover their public addresses, which is
enough on most home networks. Behind strict/corporate/mobile NATs a TURN relay is
needed. Add one in ``.streamlit/secrets.toml`` locally or in the app's *Secrets*
settings on Streamlit Community Cloud:

    [[ice_servers]]
    urls = ["turn:turn.example.com:3478", "turns:turn.example.com:443?transport=tcp"]
    username = "your-username"
    credential = "your-password"

Several ``[[ice_servers]]`` blocks may be given. Never commit real credentials.
"""
from __future__ import annotations

import streamlit as st

DEFAULT_STUN = {"urls": ["stun:stun.l.google.com:19302"]}


def _secret_ice_servers() -> list[dict]:
    try:
        entries = st.secrets.get("ice_servers", [])
    except Exception:  # no secrets.toml at all -> fine, STUN only
        return []
    servers = []
    for entry in entries or []:
        entry = dict(entry)
        urls = entry.get("urls")
        if not urls:
            continue
        server = {"urls": [urls] if isinstance(urls, str) else list(urls)}
        if entry.get("username"):
            server["username"] = str(entry["username"])
        if entry.get("credential"):
            server["credential"] = str(entry["credential"])
        servers.append(server)
    return servers


def get_rtc_configuration() -> dict:
    turn = _secret_ice_servers()
    return {"iceServers": [DEFAULT_STUN, *turn]}


def has_turn_server() -> bool:
    return any(any(u.startswith(("turn:", "turns:")) for u in s["urls"])
               for s in _secret_ice_servers())
