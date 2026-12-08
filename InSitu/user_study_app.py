"""
user_study_app.py — blind rating form for the recommendation study.

    streamlit run user_study_app.py
Each participant sees every room's original + 2-3 redesigns in RANDOM order
with neutral labels ("Design 1..") and rates each on two 1-5 scales.
Responses are appended to study/responses.csv (no names; anonymous id only).
Run prepare_study.py first. Aim for 15-20 participants.
"""
import csv, json, os, random, time
import streamlit as st

ROOT = "study"
man_path = os.path.join(ROOT, "manifest.json")
st.set_page_config(page_title="Room design study", layout="wide")
st.title("Room redesign study")
if not os.path.exists(man_path):
    st.error("Run `python prepare_study.py` first."); st.stop()
manifest = json.load(open(man_path))
rooms = list(manifest)

if "pid" not in st.session_state:
    st.write("Thanks for helping! You'll rate redesigns of a few rooms (about 5 minutes). "
             "Responses are anonymous and used only for a student research project.")
    if st.button("Start"):
        st.session_state.pid = f"P{int(time.time() * 1000) % 10**9}"
        r = random.Random(st.session_state.pid); order = rooms[:]; r.shuffle(order)
        st.session_state.order = order; st.session_state.i = 0; st.rerun()
    st.stop()

i = st.session_state.i
if i >= len(rooms):
    st.success("All done — thank you!"); st.stop()
room = st.session_state.order[i]
conds = [c for c in manifest[room] if c != "original"]
r = random.Random(f"{st.session_state.pid}-{room}"); r.shuffle(conds)

st.progress(i / len(rooms), text=f"Room {i + 1} of {len(rooms)}")
st.image(os.path.join(ROOT, manifest[room]["original"]), caption="Original room", width=420)
cols = st.columns(len(conds)); ratings = {}
for k, (col, c) in enumerate(zip(cols, conds)):
    with col:
        st.image(os.path.join(ROOT, manifest[room][c]["file"]), caption=f"Design {k + 1}", use_container_width=True)
        like = st.slider("I like this design", 1, 5, 3, key=f"l{room}{c}", help="1 = not at all, 5 = very much")
        harm = st.slider("Colours suit the room", 1, 5, 3, key=f"h{room}{c}")
        ratings[c] = (k + 1, like, harm)
if st.button("Next room"):
    path = os.path.join(ROOT, "responses.csv"); new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["participant", "room", "condition", "position", "like", "harmony", "timestamp"])
        for c, (pos, like, harm) in ratings.items():
            w.writerow([st.session_state.pid, room, c, pos, like, harm, int(time.time())])
    st.session_state.i += 1; st.rerun()
