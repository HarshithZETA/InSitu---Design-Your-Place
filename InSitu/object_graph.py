"""
object_graph.py — object detection + two knowledge graphs (WALL and FLOOR).

Pipeline
  1. Proposals : connected components of pixels that are neither wall nor floor
                 (after morphological clean-up and area filtering).
  2. Classify  : each proposal crop (padded to square, resized to 32x32) goes
                 through the CIFAR-100 household CNN (cifar_objects.py).
                 Low-confidence / "other" proposals are dropped (kept in
                 `rejected` for inspection).
  3. Placement : from geometry — for each object, the fraction of its 1-ring
                 neighbourhood that is wall vs floor. Objects touching mostly
                 wall are wall-attached, mostly floor are floor-standing.
  4. Graphs    : two networkx graphs.
        WALL graph : Wall -has_colour-> colour, Wall -adjacent_to-> objects,
                     object -has_colour-> colour, Wall -suggested-> colours
                     (edge weight = colour-harmony score with the objects).
        FLOOR graph: Floor -has_tone-> tone, Floor -supports-> objects,
                     Floor -suggested-> textures (weight = harmony score).

The harmony score is a transparent heuristic (CIELAB lightness contrast +
hue relationship), NOT a learned model. Its usefulness is tested in the user
study (user_study_app.py), not assumed.
"""
import json
import os

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx

import config as cfg
from cifar_objects import CLASSES, OTHER, preprocess

WALL_ATTACHED_CLASSES = {"clock", "television"}   # only used as a sanity prior in reports, not in decisions


# ------------------------------------------------------------------ detection
def _pad_square_crop(image_bgr, box, pad=0.1):
    x0, y0, x1, y1 = box
    h, w = image_bgr.shape[:2]
    bw, bh = x1 - x0, y1 - y0
    s = int(max(bw, bh) * (1 + pad))
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    xa, ya = max(0, cx - s // 2), max(0, cy - s // 2)
    xb, yb = min(w, xa + s), min(h, ya + s)
    crop = image_bgr[ya:yb, xa:xb]
    return cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), (32, 32), interpolation=cv2.INTER_AREA)


def propose_regions(wall_mask, floor_mask, min_frac=0.004, max_frac=0.45):
    h, w = wall_mask.shape[:2]
    cand = ((wall_mask == 0) & (floor_mask == 0)).astype(np.uint8)
    k = max(3, int(0.008 * max(h, w)) | 1)
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
    out = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        frac = area / (h * w)
        if frac < min_frac or frac > max_frac:
            continue
        out.append(dict(mask=(lab == i), box=(int(x), int(y), int(x + bw), int(y + bh)), area_frac=float(frac)))
    return out


def contact_fractions(mask, wall_mask, floor_mask):
    h, w = mask.shape
    r = max(3, int(0.02 * np.hypot(h, w)))
    m8 = mask.astype(np.uint8)
    ring = cv2.dilate(m8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))).astype(bool) & ~mask
    tot = max(ring.sum(), 1)
    return float((ring & (wall_mask > 0)).sum() / tot), float((ring & (floor_mask > 0)).sum() / tot)


def detect_objects(image_bgr, wall_mask, floor_mask, net, conf_thr=0.5, top_k=12):
    """Returns (objects, rejected). Each object: label, conf, box, area_frac,
    mean_bgr, wall_contact, floor_contact, placement."""
    import torch
    props = sorted(propose_regions(wall_mask, floor_mask), key=lambda p: -p["area_frac"])[:top_k * 2]
    if not props:
        return [], []
    crops = np.stack([_pad_square_crop(image_bgr, p["box"]) for p in props])
    with torch.no_grad():
        prob = torch.softmax(net(preprocess(crops)), 1).numpy()
    objects, rejected = [], []
    for p, pr in zip(props, prob):
        c = int(pr.argmax()); conf = float(pr[c])
        wc, fc = contact_fractions(p["mask"], wall_mask, floor_mask)
        rec = dict(label=CLASSES[c], conf=conf, box=p["box"], area_frac=p["area_frac"],
                   mean_bgr=[float(v) for v in image_bgr[p["mask"]].mean(0)],
                   wall_contact=wc, floor_contact=fc,
                   placement=("wall" if wc > fc and wc > 0.2 else "floor" if fc > 0.12 else "free"),
                   mask=p["mask"])
        (rejected if (c == OTHER or conf < conf_thr) else objects).append(rec)
    return objects[:top_k], rejected


# ------------------------------------------------------------------ colour harmony
def _lab(bgr):
    return cv2.cvtColor(np.uint8([[np.clip(bgr, 0, 255)]]), cv2.COLOR_BGR2LAB)[0, 0].astype(float)


def _hue(bgr):
    return float(cv2.cvtColor(np.uint8([[np.clip(bgr, 0, 255)]]), cv2.COLOR_BGR2HSV)[0, 0, 0]) * 2.0   # degrees


def harmony(candidate_bgr, object_bgrs, weights):
    """0..1. Lightness contrast best around dL=25-45; hue best when analogous (<35deg)
    or complementary (~180deg); near-neutral colours score neutrally on hue."""
    if not object_bgrs:
        return 0.5
    Lc = _lab(candidate_bgr); hc = _hue(candidate_bgr)
    chroma_c = np.hypot(Lc[1] - 128, Lc[2] - 128)
    s, wsum = 0.0, 0.0
    for ob, wt in zip(object_bgrs, weights):
        Lo = _lab(ob); dL = abs(Lc[0] - Lo[0]) / 2.55   # 0..100
        l_term = float(np.exp(-((dL - 35) / 25) ** 2))
        chroma_o = np.hypot(Lo[1] - 128, Lo[2] - 128)
        if min(chroma_c, chroma_o) < 12:        # one side is neutral -> hue is moot
            h_term = 0.6
        else:
            d = abs(hc - _hue(ob)); d = min(d, 360 - d)
            h_term = max(float(np.exp(-(d / 35) ** 2)), float(np.exp(-((d - 180) / 35) ** 2)))
        s += wt * (0.6 * l_term + 0.4 * h_term); wsum += wt
    return s / wsum


def rank_suggestions(objects, placement, candidates):
    """candidates: {name: bgr}. Score against objects of the given placement ('wall'|'floor')."""
    objs = [o for o in objects if o["placement"] == placement] or objects
    cols = [o["mean_bgr"] for o in objs]; wts = [o["area_frac"] for o in objs]
    return sorted(((n, harmony(c, cols, wts)) for n, c in candidates.items()), key=lambda t: -t[1])


def nearest_name(bgr, table):
    d = {n: np.linalg.norm(_lab(c) - _lab(bgr)) for n, c in table.items()}
    return min(d, key=d.get)


# ------------------------------------------------------------------ graphs
def build_graphs(image_bgr, wall_mask, floor_mask, objects, top_n=3):
    wall_cands = dict(cfg.WALL_COLORS)
    floor_cands = {n: d["bgr"] for n, d in cfg.FLOOR_TEXTURES.items()}
    total = wall_mask.size
    wall_bgr = image_bgr[wall_mask > 0].mean(0) if (wall_mask > 0).any() else np.array([128, 128, 128.])
    floor_bgr = image_bgr[floor_mask > 0].mean(0) if (floor_mask > 0).any() else np.array([128, 128, 128.])

    Gw, Gf = nx.DiGraph(), nx.DiGraph()
    Gw.add_node("Wall", kind="surface", area_pct=float((wall_mask > 0).sum() / total * 100))
    Gf.add_node("Floor", kind="surface", area_pct=float((floor_mask > 0).sum() / total * 100))

    wc = nearest_name(wall_bgr, wall_cands)
    Gw.add_node(f"colour:{wc}", kind="current_colour"); Gw.add_edge("Wall", f"colour:{wc}", rel="has_colour")
    ft = nearest_name(floor_bgr, floor_cands)
    Gf.add_node(f"tone:{ft}", kind="current_tone"); Gf.add_edge("Floor", f"tone:{ft}", rel="has_tone(nearest)")

    for i, o in enumerate(objects):
        nid = f"{o['label']}#{i}"
        oc = nearest_name(o["mean_bgr"], wall_cands)
        if o["placement"] == "wall":
            Gw.add_node(nid, kind="object", conf=o["conf"]); Gw.add_edge("Wall", nid, rel="adjacent_to", weight=o["wall_contact"])
            Gw.add_node(f"obj-colour:{oc}", kind="colour"); Gw.add_edge(nid, f"obj-colour:{oc}", rel="has_colour")
        if o["placement"] == "floor":
            Gf.add_node(nid, kind="object", conf=o["conf"]); Gf.add_edge("Floor", nid, rel="supports", weight=o["floor_contact"])
            Gf.add_node(f"obj-colour:{oc}", kind="colour"); Gf.add_edge(nid, f"obj-colour:{oc}", rel="has_colour")

    sug = {"wall": rank_suggestions(objects, "wall", wall_cands)[:top_n],
           "floor": rank_suggestions(objects, "floor", floor_cands)[:top_n]}
    for n, s in sug["wall"]:
        Gw.add_node(f"suggest:{n}", kind="suggestion"); Gw.add_edge("Wall", f"suggest:{n}", rel="suggested", weight=float(s))
    for n, s in sug["floor"]:
        Gf.add_node(f"suggest:{n}", kind="suggestion"); Gf.add_edge("Floor", f"suggest:{n}", rel="suggested", weight=float(s))
    return Gw, Gf, sug


COLORS = {"surface": "#4c78a8", "object": "#f58518", "colour": "#bab0ac", "current_colour": "#9d755d",
          "current_tone": "#9d755d", "suggestion": "#54a24b"}


def draw_graph(G, title, path):
    fig, ax = plt.subplots(figsize=(8, 6))
    root = [n for n, d in G.nodes(data=True) if d.get("kind") == "surface"][0]
    pos = nx.spring_layout(G, seed=3, k=1.4, iterations=200)
    pos = nx.shell_layout(G, nlist=[[root], [n for n in G if n != root]]) if len(G) < 4 else pos
    nx.draw_networkx_nodes(G, pos, node_color=[COLORS[G.nodes[n].get("kind", "colour")] for n in G],
                           node_size=[1800 if n == root else 1100 for n in G], ax=ax)
    nx.draw_networkx_labels(G, pos, labels={n: n.split(":")[-1].split("#")[0] for n in G}, font_size=8, ax=ax)
    nx.draw_networkx_edges(G, pos, ax=ax, arrows=True, arrowsize=14, width=[1 + 3 * G[u][v].get("weight", 0.3) for u, v in G.edges],
                           connectionstyle="arc3,rad=0.08", node_size=1100)
    nx.draw_networkx_edge_labels(G, pos, ax=ax, font_size=6,
                                 edge_labels={(u, v): f"{d['rel']}" + (f" {d['weight']:.2f}" if "weight" in d else "")
                                              for u, v, d in G.edges(data=True)})
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=c, label=k) for k, c in COLORS.items()], fontsize=7, loc="lower left")
    ax.set_title(title); ax.axis("off"); fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def graph_to_dict(G):
    return {"nodes": [dict(id=n, **d) for n, d in G.nodes(data=True)],
            "edges": [dict(source=u, target=v, **d) for u, v, d in G.edges(data=True)]}


def draw_detections(image_bgr, objects, rejected=None):
    vis = image_bgr.copy()
    for o in objects:
        x0, y0, x1, y1 = o["box"]
        col = {"wall": (66, 133, 244), "floor": (60, 180, 75), "free": (180, 180, 180)}[o["placement"]]
        cv2.rectangle(vis, (x0, y0), (x1, y1), col, 2)
        cv2.putText(vis, f"{o['label']} {o['conf']:.2f} [{o['placement']}]", (x0, max(12, y0 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
    return vis


def run_on_image(image_bgr, wall_mask, floor_mask, net, out_dir, tag="room"):
    os.makedirs(out_dir, exist_ok=True)
    objs, rej = detect_objects(image_bgr, wall_mask, floor_mask, net)
    Gw, Gf, sug = build_graphs(image_bgr, wall_mask, floor_mask, objs)
    draw_graph(Gw, "Wall knowledge graph", os.path.join(out_dir, f"{tag}_wall_graph.png"))
    draw_graph(Gf, "Floor knowledge graph", os.path.join(out_dir, f"{tag}_floor_graph.png"))
    cv2.imwrite(os.path.join(out_dir, f"{tag}_detections.jpg"), draw_detections(image_bgr, objs))
    json.dump({"wall_graph": graph_to_dict(Gw), "floor_graph": graph_to_dict(Gf), "suggestions": sug,
               "objects": [{k: v for k, v in o.items() if k != "mask"} for o in objs],
               "n_rejected": len(rej)}, open(os.path.join(out_dir, f"{tag}_graphs.json"), "w"), indent=2)
    return objs, rej, Gw, Gf, sug
