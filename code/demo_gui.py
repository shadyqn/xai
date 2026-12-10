"""
Live demo app – "HIT-O-METER": game-themed Video Game Success Predictor with SHAP + LIME explanations.
Run:  python demo_gui.py      (keep vgsales.csv in the same folder)
Pick the inputs, click "Predict & Explain". The first prediction becomes the BASELINE;
change an input and predict again to see how the prediction and both explanations move.
"""
import os, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier
import shap
from lime.lime_tabular import LimeTabularExplainer

SEED = 42
CAT = ["Platform", "Genre", "Publisher_grp"]
NUM = ["Year", "Name_words", "Has_number", "Has_colon"]
FEATURES = CAT + NUM
# --- arcade colour palette ---
BG, PANEL, PANEL2, DIM = "#0B0B1E", "#16163A", "#22225A", "#2A2A55"
CYAN, MAGENTA, YELLOW, GREEN, TEXT, GREY = "#00F5FF", "#FF2E97", "#FFD400", "#39FF14", "#E8E8FF", "#8888BB"
POS, NEG = GREEN, MAGENTA          # chart colours: pushes towards HIT / towards FLOP
FONT = "Consolas"


class Engine:
    """Same data preparation, model and explainers as the notebook (Sections 1-4)."""
    def __init__(self, csv):
        df = pd.read_csv(csv).dropna(subset=["Year", "Publisher"]).copy()
        df["Year"] = df["Year"].astype(int)
        df["Success"] = (df["Global_Sales"] >= 0.5).astype(int)
        top = df["Publisher"].value_counts().head(20).index
        df["Publisher_grp"] = np.where(df["Publisher"].isin(top), df["Publisher"], "Other")
        df["Name_words"] = df["Name"].str.split().str.len()
        df["Has_number"] = df["Name"].str.contains(r"\d").astype(int)
        df["Has_colon"] = df["Name"].str.contains(":").astype(int)
        X, y = df[FEATURES], df["Success"]
        Xtr, _, ytr, _ = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
        pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT), ("num", "passthrough", NUM)])
        self.pipe = Pipeline([("pre", pre), ("model", XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
            eval_metric="logloss", random_state=SEED, n_jobs=-1))]).fit(Xtr, ytr)
        names = [n.split("__", 1)[1] for n in self.pipe.named_steps["pre"].get_feature_names_out()]
        self.col_group = np.array([self._group(n) for n in names])
        self.explainer = shap.TreeExplainer(self.pipe.named_steps["model"])
        # choices for the drop-downs
        self.platforms = sorted(df["Platform"].unique()); self.genres = sorted(df["Genre"].unique())
        self.publishers = sorted(p for p in df["Publisher_grp"].unique() if p != "Other") + ["Other"]
        # LIME setup (categoricals are label-encoded for LIME and decoded before scoring)
        self.lime_cat = CAT + ["Has_number", "Has_colon"]
        vals = {c: sorted(df[c].unique()) for c in CAT}; vals.update({"Has_number": [0, 1], "Has_colon": [0, 1]})
        self.enc = {c: {v: i for i, v in enumerate(vals[c])} for c in self.lime_cat}
        self.dec = {c: {i: v for v, i in self.enc[c].items()} for c in self.lime_cat}
        self.lime = LimeTabularExplainer(
            self._encode(Xtr), feature_names=FEATURES, class_names=["No", "Yes"], mode="classification",
            categorical_features=[FEATURES.index(c) for c in self.lime_cat],
            categorical_names={FEATURES.index(c): [str(v) for v in vals[c]] for c in self.lime_cat}, random_state=SEED)

    @staticmethod
    def _group(n):
        for g in ["Publisher_grp", "Platform", "Genre"]:
            if n.startswith(g + "_"): return g
        return n
    def _encode(self, frame):
        a = frame[FEATURES].copy()
        for c in self.lime_cat: a[c] = a[c].map(self.enc[c])
        return a.values.astype(float)
    def _decode(self, arr):
        f = pd.DataFrame(arr, columns=FEATURES)
        for c in self.lime_cat: f[c] = f[c].round().astype(int).map(self.dec[c])
        for c in ["Year", "Name_words"]: f[c] = f[c].round().astype(int)
        return f

    def make_row(self, platform, genre, publisher, year, title):
        title = title.strip()
        return pd.DataFrame([{"Platform": platform, "Genre": genre, "Publisher_grp": publisher, "Year": int(year),
                              "Name_words": max(1, len(title.split())), "Has_number": int(any(ch.isdigit() for ch in title)),
                              "Has_colon": int(":" in title)}])[FEATURES]

    def explain(self, row, lime_samples=2000):
        p = float(self.pipe.predict_proba(row)[0, 1])
        sv = self.explainer.shap_values(self.pipe.named_steps["pre"].transform(row))[0]
        shap_vals = np.array([sv[self.col_group == f].sum() for f in FEATURES])
        e = self.lime.explain_instance(self._encode(row)[0], lambda a: self.pipe.predict_proba(self._decode(a)),
                                       num_features=len(FEATURES), num_samples=lime_samples)
        rules = e.as_list(label=1)
        return {"p": p, "shap_labels": [f"{f} = {row.iloc[0][f]}" for f in FEATURES], "shap": shap_vals,
                "lime_labels": [r for r, _ in rules], "lime": np.array([w for _, w in rules])}



RANKS = [(0.10, "GAME OVER  (FLOP)", MAGENTA), (0.25, "SIDE QUEST  (NICHE)", "#FF8A3D"), (0.50, "RISING STAR", YELLOW),
         (0.75, "FAN FAVORITE", "#9CFF57"), (1.01, "LEGENDARY HIT!", GREEN)]
TIPS = ["TIP: change ONE input at a time to see what really moves the score.",
        "TIP: green bars push towards a HIT, pink bars push towards a FLOP.",
        "TIP: SHAP is exact; LIME is a noisy local approximation - compare signs and ranking.",
        "TIP: try PC or an unknown studio to see the biggest drops!",
        "TIP: a digit in the title (a sequel!) gives a small boost."]
TITLES = ["Cyber Quest", "Dragon Ranger 2", "Kart Mania", "Pixel Heroes", "Galaxy Strike: Redux", "Farm Frenzy 3",
          "Shadow Blade", "Block Party", "Space Tycoon", "Ninja Dash 4"]


def run_gui():
    import tkinter as tk
    from tkinter import ttk, messagebox, filedialog
    import random
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

    root = tk.Tk(); root.title("HIT-O-METER - Will your game be a hit?"); root.geometry("1340x840"); root.minsize(1100, 720)
    root.configure(bg=BG)
    status = tk.StringVar(value="LOADING... training the model (a few seconds)")
    tk.Label(root, textvariable=status, bg=BG, fg=GREY, font=(FONT, 10, "bold"), anchor="w").pack(side="bottom", fill="x", padx=12, pady=4)
    root.update()
    csv = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vgsales.csv")
    if not os.path.exists(csv):
        messagebox.showerror("Missing file", "Put vgsales.csv in the same folder as demo_gui.py"); return
    eng = Engine(csv)

    # ---------- ttk dark style for drop-downs ----------
    style = ttk.Style()
    try: style.theme_use("clam")
    except Exception: pass
    style.configure("Game.TCombobox", fieldbackground=PANEL2, background=PANEL2, foreground=TEXT, arrowcolor=CYAN,
                    bordercolor=CYAN, lightcolor=PANEL2, darkcolor=PANEL2, selectbackground=PANEL2, selectforeground=TEXT)
    style.map("Game.TCombobox", fieldbackground=[("readonly", PANEL2)], foreground=[("readonly", TEXT)],
              selectbackground=[("readonly", PANEL2)], selectforeground=[("readonly", TEXT)])
    root.option_add("*TCombobox*Listbox.background", PANEL2); root.option_add("*TCombobox*Listbox.foreground", TEXT)
    root.option_add("*TCombobox*Listbox.selectBackground", MAGENTA); root.option_add("*TCombobox*Listbox.selectForeground", BG)
    root.option_add("*TCombobox*Listbox.font", (FONT, 11))

    # ---------- banner ----------
    banner = tk.Canvas(root, height=74, bg=BG, highlightthickness=0); banner.pack(fill="x", padx=12, pady=(10, 0))
    banner.create_text(23, 33, text="\u2605 HIT-O-METER \u2605", anchor="w", fill=MAGENTA, font=(FONT, 30, "bold"))
    banner.create_text(20, 30, text="\u2605 HIT-O-METER \u2605", anchor="w", fill=CYAN, font=(FONT, 30, "bold"))
    banner.create_text(22, 62, text="Build a game. Will it sell 500,000+ copies? An explainable-AI arcade (SHAP + LIME)",
                       anchor="w", fill=TEXT, font=(FONT, 11))
    blink = tk.Label(banner, text="\u25B6 PRESS START", bg=BG, fg=YELLOW, font=(FONT, 16, "bold")); banner.create_window(1300, 36, window=blink, anchor="e")
    def blinker():
        blink.config(fg=BG if blink.cget("fg") == YELLOW else YELLOW); root.after(600, blinker)
    root.after(600, blinker)

    body = tk.Frame(root, bg=BG); body.pack(fill="both", expand=True, padx=12, pady=8)
    left = tk.Frame(body, bg=PANEL, highlightbackground=CYAN, highlightthickness=2); left.pack(side="left", fill="y", padx=(0, 10))
    right = tk.Frame(body, bg=BG); right.pack(side="left", fill="both", expand=True)

    # ---------- left: character select ----------
    tk.Label(left, text="CHARACTER SELECT", bg=PANEL, fg=YELLOW, font=(FONT, 14, "bold")).pack(anchor="w", padx=14, pady=(12, 2))
    def lab(t): tk.Label(left, text=t, bg=PANEL, fg=CYAN, font=(FONT, 10, "bold")).pack(anchor="w", padx=14, pady=(8, 0))
    def combo(t, values, default):
        lab(t); v = tk.StringVar(value=default)
        ttk.Combobox(left, textvariable=v, values=values, state="readonly", width=28, style="Game.TCombobox", font=(FONT, 11, "bold")).pack(anchor="w", padx=14)
        return v
    platform = combo("CONSOLE", eng.platforms, "PS3")
    genre = combo("GENRE", eng.genres, "Action")
    publisher = combo("STUDIO  (Other = small / unlisted)", eng.publishers, "Electronic Arts")
    lab("RELEASE YEAR  (1980-2020)")
    year = tk.StringVar(value="2010")
    tk.Spinbox(left, from_=1980, to=2020, textvariable=year, width=8, bg=PANEL2, fg=TEXT, buttonbackground=PANEL, insertbackground=TEXT,
               relief="flat", font=(FONT, 12, "bold")).pack(anchor="w", padx=14)
    lab("GAME TITLE  (digit = sequel, ':' = subtitle)")
    title = tk.StringVar(value="Super Racer")
    tk.Entry(left, textvariable=title, width=30, bg=PANEL2, fg=TEXT, insertbackground=TEXT, relief="flat", font=(FONT, 11, "bold")).pack(anchor="w", padx=14)

    def make_button(parent, text, color, cmd, size=12):
        b = tk.Button(parent, text=text, command=cmd, bg=color, fg=BG, activebackground=TEXT, activeforeground=BG, relief="flat", bd=0,
                      font=(FONT, size, "bold"), padx=8, pady=7, cursor="hand2")
        b.bind("<Enter>", lambda e: b.config(bg=TEXT)); b.bind("<Leave>", lambda e: b.config(bg=color)); return b

    tk.Label(left, text="QUICK PICKS", bg=PANEL, fg=YELLOW, font=(FONT, 11, "bold")).pack(anchor="w", padx=14, pady=(16, 2))
    qp = tk.Frame(left, bg=PANEL); qp.pack(fill="x", padx=14)
    PRESETS = {"RETRO ICON": ("NES", "Platform", "Nintendo", 1988, "Super Hero Bros 3"),
               "NEXT-GEN SHOOTER": ("PS4", "Shooter", "Activision", 2015, "Black Ops: Warfare"),
               "INDIE UNDERDOG": ("PC", "Strategy", "Other", 2012, "Tiny Tactics")}
    def set_inputs(p, g, s, y, t):
        platform.set(p if p in eng.platforms else eng.platforms[0]); genre.set(g if g in eng.genres else eng.genres[0])
        publisher.set(s if s in eng.publishers else "Other"); year.set(str(y)); title.set(t)
    def preset(name): set_inputs(*PRESETS[name]); predict()
    def randomize():
        set_inputs(random.choice(eng.platforms), random.choice(eng.genres), random.choice(eng.publishers), random.randint(1990, 2016), random.choice(TITLES)); predict()
    for i, name in enumerate(PRESETS):
        make_button(qp, name, PANEL2, lambda n=name: preset(n), 10).grid(row=i // 2, column=i % 2, sticky="ew", padx=2, pady=2)
    make_button(qp, "RANDOM!", YELLOW, randomize, 10).grid(row=1, column=1, sticky="ew", padx=2, pady=2)
    for b in qp.winfo_children(): b.config(fg=TEXT if b.cget("bg") == PANEL2 else BG)
    qp.columnconfigure(0, weight=1); qp.columnconfigure(1, weight=1)

    make_button(left, "\u25B6  START", GREEN, lambda: predict(), 16).pack(fill="x", padx=14, pady=(18, 4))
    make_button(left, "RESET BASELINE", MAGENTA, lambda: reset(), 11).pack(fill="x", padx=14, pady=2)
    make_button(left, "SAVE SNAPSHOT", CYAN, lambda: save(), 11).pack(fill="x", padx=14, pady=(2, 14))

    # ---------- right: HUD with two score cards ----------
    NSEG, SEGW, GAP = 20, 15, 3
    hud = tk.Frame(right, bg=BG); hud.pack(fill="x")
    hud.columnconfigure(0, weight=1); hud.columnconfigure(2, weight=1)
    def seg_color(i):
        f = i / (NSEG - 1)
        a, b, t = ((255, 46, 80), (255, 212, 0), f / 0.5) if f < 0.5 else ((255, 212, 0), (57, 255, 20), (f - 0.5) / 0.5)
        return "#%02x%02x%02x" % tuple(int(a[k] + (b[k] - a[k]) * t) for k in range(3))
    def draw_meter(cv, lit):
        cv.delete("all")
        for i in range(NSEG):
            x = i * (SEGW + GAP); cv.create_rectangle(x, 2, x + SEGW, 26, fill=seg_color(i) if i < lit else DIM, outline="")
    def make_card(col, name, color):
        f = tk.Frame(hud, bg=PANEL, highlightbackground=color, highlightthickness=2); f.grid(row=0, column=col, sticky="nsew")
        tk.Label(f, text=name, bg=PANEL, fg=color, font=(FONT, 11, "bold")).pack(anchor="w", padx=12, pady=(8, 0))
        pct = tk.Label(f, text="--", bg=PANEL, fg=TEXT, font=(FONT, 36, "bold")); pct.pack(anchor="w", padx=12)
        cv = tk.Canvas(f, width=NSEG * (SEGW + GAP), height=28, bg=PANEL, highlightthickness=0); cv.pack(anchor="w", padx=12)
        rank = tk.Label(f, text="WAITING FOR PLAYER...", bg=PANEL, fg=GREY, font=(FONT, 11, "bold")); rank.pack(anchor="w", padx=12, pady=(3, 10))
        draw_meter(cv, 0); return {"pct": pct, "cv": cv, "rank": rank, "token": 0}
    base_card = make_card(0, "PLAYER 1  -  BASELINE", CYAN)
    mid = tk.Frame(hud, bg=BG); mid.grid(row=0, column=1, padx=8)
    badge = tk.StringVar(value="VS")
    badge_lbl = tk.Label(mid, textvariable=badge, bg=BG, fg=YELLOW, font=(FONT, 16, "bold"), justify="center", width=12); badge_lbl.pack()
    cur_card = make_card(2, "PLAYER 2  -  CURRENT", MAGENTA)

    def show_card(card, p):
        card["token"] += 1; tok = card["token"]; target = int(round(p * NSEG))
        _, name, col = next(r for r in RANKS if p < r[0])
        card["pct"].config(text=f"{p:.1%}", fg=col); card["rank"].config(text=name, fg=col)
        def step(k=0):
            if card["token"] != tok: return
            draw_meter(card["cv"], k)
            if k < target: root.after(28, lambda: step(k + 1))
        step(0)
    def clear_card(card):
        card["token"] += 1; card["pct"].config(text="--", fg=TEXT); card["rank"].config(text="WAITING FOR PLAYER...", fg=GREY); draw_meter(card["cv"], 0)

    why = tk.StringVar(value="Press START to play your first game. That prediction becomes the baseline.")
    tk.Label(right, textvariable=why, bg=PANEL, fg=TEXT, font=(FONT, 11, "bold"), justify="left", anchor="w", padx=12, pady=8,
             highlightbackground=YELLOW, highlightthickness=1).pack(fill="x", pady=(8, 6))

    fig = Figure(figsize=(9, 6), dpi=100, facecolor=PANEL)
    canvas = FigureCanvasTkAgg(fig, master=right); canvas.get_tk_widget().pack(fill="both", expand=True)
    state = {"base": None, "cur": None}

    def barh(ax, labels, vals, ttl, xl, tcol):
        ax.set_facecolor(PANEL); vals = np.array(vals); labels = np.array(labels); o = np.argsort(np.abs(vals))
        ax.barh(labels[o], vals[o], color=[POS if v > 0 else NEG for v in vals[o]])
        ax.axvline(0, c=TEXT, lw=.8); ax.set_title(ttl, fontsize=10, fontweight="bold", color=tcol); ax.set_xlabel(xl, fontsize=8, color=GREY)
        ax.tick_params(labelsize=8, colors=TEXT)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
        for s in ("left", "bottom"): ax.spines[s].set_color(GREY)

    def draw_idle():
        fig.clear(); fig.text(0.5, 0.55, "INSERT COIN", ha="center", color=YELLOW, fontsize=26, fontweight="bold")
        fig.text(0.5, 0.45, "Press START to see the SHAP and LIME explanations", ha="center", color=TEXT, fontsize=12); canvas.draw()
    def draw():
        fig.clear(); items = [("PLAYER 1", state["base"], CYAN)] + ([("PLAYER 2", state["cur"], MAGENTA)] if state["cur"] else [])
        axs = fig.subplots(2, len(items), squeeze=False)
        for c, (tag, r, col) in enumerate(items):
            barh(axs[0, c], r["shap_labels"], r["shap"], f"SHAP - {tag}  (P = {r['p']:.0%})", "contribution in log-odds  (green = towards HIT)", col)
            barh(axs[1, c], r["lime_labels"], r["lime"], f"LIME - {tag}", "local weight towards P(hit)", col)
        fig.tight_layout(); canvas.draw()
    draw_idle()

    def combo_text(d):
        if d >= 20: return "SUPER COMBO!", GREEN
        if d >= 5: return "LEVEL UP!", "#9CFF57"
        if d > -5: return "STEADY", YELLOW
        if d > -20: return "OUCH!", "#FF8A3D"
        return "CRITICAL HIT!", MAGENTA

    def predict():
        try:
            y = int(year.get()); assert 1980 <= y <= 2020
        except Exception:
            messagebox.showwarning("Invalid year", "Year must be a whole number between 1980 and 2020."); return
        status.set("LOADING... computing SHAP + LIME"); root.update_idletasks()
        r = eng.explain(eng.make_row(platform.get(), genre.get(), publisher.get(), y, title.get()))
        if state["base"] is None:
            state["base"], state["cur"] = r, None; show_card(base_card, r["p"]); clear_card(cur_card); badge.set("VS"); badge_lbl.config(fg=YELLOW)
        else:
            state["cur"] = r; show_card(cur_card, r["p"]); d = 100 * (r["p"] - state["base"]["p"]); txt, col = combo_text(d)
            badge.set(f"{d:+.1f} PP\n{txt}"); badge_lbl.config(fg=col)
        s = r["shap"]; up, dn = int(np.argmax(s)), int(np.argmin(s))
        why.set(f"\u25B2 BIGGEST BOOST : {r['shap_labels'][up]}  ({s[up]:+.2f})\n\u25BC BIGGEST DRAG  : {r['shap_labels'][dn]}  ({s[dn]:+.2f})\n"
                + ("Now change one input and press START again to fight the baseline!" if state["cur"] is None else "Compare both rounds in the charts below."))
        draw(); status.set(random.choice(TIPS))

    def reset():
        state["base"], state["cur"] = None, None; clear_card(base_card); clear_card(cur_card); badge.set("VS"); badge_lbl.config(fg=YELLOW)
        why.set("Baseline cleared. Press START: the next game becomes Player 1."); draw_idle(); status.set("READY")

    def save():
        f = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG image", "*.png")])
        if f: fig.savefig(f, dpi=170, bbox_inches="tight", facecolor=fig.get_facecolor())

    root.bind("<Return>", lambda e: predict())
    status.set("READY - choose your game and press START (or hit Enter)")
    root.mainloop()


if __name__ == "__main__":
    run_gui()
