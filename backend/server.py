from pathlib import Path
from typing import List, Literal

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

# ---------------------------------------------------------------------------
# Constants & Model Architecture (matches your Colab StandardLSTM code)
# ---------------------------------------------------------------------------
MAX_GAP = 30 * 60
INT_W = {"view": 1, "addtocart": 2, "transaction": 3}
W = dict(d=0.25, f=0.25, r=0.25, i=0.25)
FEATS = ["d", "f", "r", "i", "rips"]
SEQ_LEN = 30
DEV = "cuda" if torch.cuda.is_available() else "cpu"


class StandardLSTM(nn.Module):
    """Plain LSTM: reads the RIPS feature sequence, predicts next-step RIPS at every step.
    `dt` is accepted only so the call signature stays compatible; it is ignored."""

    def __init__(self, in_dim=len(FEATS), hid=64, layers=1, dropout=0.0):
        super().__init__()
        self.lstm = nn.LSTM(
            in_dim,
            hid,
            num_layers=layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.head = nn.Linear(hid, 1)

    def forward(self, x, dt=None):
        out, _ = self.lstm(x)  # (B, L, hid)
        return torch.sigmoid(self.head(out)).squeeze(-1)


# Load trained weights if present; otherwise initialize weights cleanly
model = StandardLSTM(in_dim=len(FEATS), hid=64, layers=1, dropout=0.0).to(DEV)
weights_path = Path(__file__).parent / "lstm_weights.pt"
if weights_path.exists():
    model.load_state_dict(torch.load(weights_path, map_location=DEV, weights_only=True))
model.eval()

# ---------------------------------------------------------------------------
# Simulated Product Catalog Mapped to Retailrocket-Style Category IDs
# ---------------------------------------------------------------------------
PRODUCTS = [
    {"itemid": 104201, "categoryid": 1042, "name": "StudioPro ANC Headphones", "price": 249.00, "desc": "Over-ear adaptive active noise cancellation with 40-hour battery and lossless USB-C audio.", "tag": "Bestseller", "icon": "headphones"},
    {"itemid": 104202, "categoryid": 1042, "name": "PulseBuds Wireless Earbuds", "price": 129.00, "desc": "Compact spatial-audio earbuds with multipoint Bluetooth and sweat-resistant acoustic seal.", "tag": "Trending", "icon": "earbuds"},
    {"itemid": 104203, "categoryid": 1042, "name": "SoundBar Mini Desk Speaker", "price": 89.00, "desc": "Low-profile stereo soundbar tuned for near-field desktop listening and crisp vocals.", "tag": "Compact", "icon": "speaker"},
    {"itemid": 104204, "categoryid": 1042, "name": "VinylCast Belt Turntable", "price": 319.00, "desc": "Precision aluminum platter with built-in phono preamp and wireless streaming output.", "tag": "Studio Pick", "icon": "turntable"},
    {"itemid": 208501, "categoryid": 2085, "name": "AeroFit Pro GPS Watch", "price": 279.00, "desc": "Dual-band GPS training watch with continuous HRV recovery insights and sapphire lens.", "tag": "Top Rated", "icon": "watch"},
    {"itemid": 208502, "categoryid": 2085, "name": "VitalRing Smart Band", "price": 199.00, "desc": "Featherweight titanium ring tracking sleep stages, resting heart rate, and readiness.", "tag": "Minimalist", "icon": "ring"},
    {"itemid": 208503, "categoryid": 2085, "name": "Tempo Smart Jump Rope", "price": 49.00, "desc": "Ball-bearing weighted handles with optical lap counter and interval coaching sync.", "tag": "Cardio", "icon": "rope"},
    {"itemid": 208504, "categoryid": 2085, "name": "HydroTrack Smart Bottle", "price": 64.00, "desc": "Insulated stainless bottle with gentle glow hydration reminders and sip tracking.", "tag": "Daily", "icon": "bottle"},
    {"itemid": 311001, "categoryid": 3110, "name": "BaristaCraft Espresso Machine", "price": 449.00, "desc": "PID-stabilized 15-bar thermal block with commercial 58mm portafilter and steam wand.", "tag": "Flagship", "icon": "espresso"},
    {"itemid": 311002, "categoryid": 3110, "name": "PrecisionBurr Coffee Grinder", "price": 139.00, "desc": "38-step hardened steel conical burrs for consistent espresso and pour-over extraction.", "tag": "Essential", "icon": "grinder"},
    {"itemid": 311003, "categoryid": 3110, "name": "PourMaster Gooseneck Kettle", "price": 79.00, "desc": "Degree-accurate temperature control kettle with precision flow-rate spout.", "tag": "Barista", "icon": "kettle"},
    {"itemid": 311004, "categoryid": 3110, "name": "AeroFrother Milk Steamer", "price": 54.00, "desc": "One-touch hot and cold microfoam pitcher with non-stick magnetic whisk.", "tag": "Quick Brew", "icon": "frother"},
    {"itemid": 420401, "categoryid": 4204, "name": "KeyForge 75% Mechanical Keyboard", "price": 169.00, "desc": "Gasket-mounted CNC aluminum chassis with hot-swappable tactile switches and PBT caps.", "tag": "Creator Pick", "icon": "keyboard"},
    {"itemid": 420402, "categoryid": 4204, "name": "ErgoGlide Vertical Mouse", "price": 74.00, "desc": "Natural handshake posture wireless mouse with whisper-quiet clicks and 3-device pairing.", "tag": "Ergonomic", "icon": "mouse"},
    {"itemid": 420403, "categoryid": 4204, "name": "LumiBar Monitor Light", "price": 59.00, "desc": "Asymmetric optical desk light illuminating workspace without screen glare.", "tag": "Desk Upgrade", "icon": "lamp"},
    {"itemid": 420404, "categoryid": 4204, "name": "Nomad Aluminum Laptop Stand", "price": 45.00, "desc": "Foldable ventilated riser elevating laptops to eye level for clean desk ergonomics.", "tag": "Portable", "icon": "stand"},
    {"itemid": 531801, "categoryid": 5318, "name": "TrailPack 28L Weatherproof Pack", "price": 159.00, "desc": "Abrasion-resistant recycled ripstop commuter & trail pack with padded 16-inch sleeve.", "tag": "All-Weather", "icon": "backpack"},
    {"itemid": 531802, "categoryid": 5318, "name": "Lumina Camp Lantern", "price": 39.00, "desc": "Dimmable warm-to-daylight rechargeable lantern with integrated USB power bank.", "tag": "Camp Ready", "icon": "lantern"},
    {"itemid": 531803, "categoryid": 5318, "name": "ThermoFlask 32oz Insulated", "price": 36.00, "desc": "Double-wall vacuum steel flask keeping drinks cold 24h or piping hot 12h on trail.", "tag": "Durable", "icon": "flask"},
    {"itemid": 531804, "categoryid": 5318, "name": "SkyDome Ultralight Tent (2P)", "price": 289.00, "desc": "Two-person freestanding ripstop shelter with aluminum poles and dual vestibules.", "tag": "Expedition", "icon": "tent"},
]


# ---------------------------------------------------------------------------
# FastAPI App & Endpoints
# ---------------------------------------------------------------------------
app = FastAPI(title="NovaCart Recommendation Service")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class EventIn(BaseModel):
    itemid: int
    categoryid: int
    event: Literal["view", "addtocart", "transaction"]
    timestamp: int  # Unix ms


class RecommendRequest(BaseModel):
    visitorid: int
    session_id: str
    events: List[EventIn]
    k: int = 4


def score_categories_with_lstm(events: List[EventIn]) -> List[int]:
    """Compute step-wise RIPS and run StandardLSTM to rank categories silently."""
    if not events:
        return []

    df = pd.DataFrame([e.model_dump() for e in events])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    df = df.sort_values("timestamp", kind="stable").reset_index(drop=True)
    gap = df["timestamp"].diff().dt.total_seconds().clip(upper=MAX_GAP).fillna(0).values

    T = min(len(df), SEQ_LEN)
    df = df.iloc[-T:].reset_index(drop=True)
    gap = gap[-T:]

    c = df["categoryid"].values
    secs = (df["timestamp"] - df["timestamp"].min()).dt.total_seconds().values
    iw = df["event"].map(INT_W).fillna(1).values.astype(float)

    uniq, idx = np.unique(c, return_inverse=True)
    C = len(uniq)
    oh = np.zeros((T, C))
    oh[np.arange(T), idx] = 1

    dwell = np.zeros((T, C))
    if T > 1:
        dwell[1:] = gap[1:, None] * oh[:-1]
    cum_dwell = dwell.cumsum(0)
    cum_cnt = oh.cumsum(0)
    cum_int = (iw[:, None] * oh).cumsum(0)
    steps = np.arange(1, T + 1)[:, None]

    tot = cum_dwell.sum(1, keepdims=True)
    D = np.divide(cum_dwell, tot, out=np.zeros_like(cum_dwell), where=tot > 0)
    F = cum_cnt / steps
    I = cum_int / (3 * steps)
    last = np.maximum.accumulate(np.where(oh > 0, np.arange(T)[:, None], 0), axis=0)
    rec_min = (secs[:, None] - secs[last]) / 60.0
    R = 1.0 / (1.0 + rec_min)
    RIPS = W["d"] * D + W["f"] * F + W["r"] * R + W["i"] * I

    # Build one sequence per seen category and predict next-step RIPS via StandardLSTM
    X = np.zeros((C, SEQ_LEN, len(FEATS)), dtype=np.float32)
    last_pos = np.zeros(C, dtype=int)

    for ci in range(C):
        valid_steps = np.flatnonzero(cum_cnt[:, ci] > 0)
        for pos, t in enumerate(valid_steps[:SEQ_LEN]):
            X[ci, pos] = [D[t, ci], F[t, ci], R[t, ci], I[t, ci], RIPS[t, ci]]
            last_pos[ci] = pos

    with torch.no_grad():
        xt = torch.tensor(X, device=DEV)
        preds = model(xt).cpu().numpy()

    latest_scores = {int(uniq[ci]): float(preds[ci, last_pos[ci]]) for ci in range(C)}
    return [cat for cat, _ in sorted(latest_scores.items(), key=lambda x: x[1], reverse=True)]


@app.get("/")
def serve_ui():
    ui_path = Path(__file__).parent / "storefront_ui.html"
    if ui_path.exists():
        return FileResponse(ui_path)
    return {"status": "ok", "message": "Place storefront_ui.html next to server.py"}


@app.post("/api/recommend")
def recommend(req: RecommendRequest):
    ranked_cats = score_categories_with_lstm(req.events)
    purchased = {e.itemid for e in req.events if e.event == "transaction"}

    # Map ranked categories -> product objects only (no RIPS or pred scores returned)
    chosen = []
    seen_ids = set()
    max_per_cat = req.k if len(ranked_cats) == 1 else 2

    for cat_id in ranked_cats:
        taken = 0
        for prod in PRODUCTS:
            if len(chosen) >= req.k:
                break
            if prod["categoryid"] == cat_id and prod["itemid"] not in purchased and prod["itemid"] not in seen_ids:
                chosen.append(prod)
                seen_ids.add(prod["itemid"])
                taken += 1
                if taken >= max_per_cat:
                    break

    if len(chosen) < req.k:
        for prod in PRODUCTS:
            if len(chosen) >= req.k:
                break
            if prod["itemid"] not in purchased and prod["itemid"] not in seen_ids:
                chosen.append(prod)
                seen_ids.add(prod["itemid"])

    return {"products": chosen[: req.k]}