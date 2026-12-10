# Live demonstration guide (about 5 minutes)

**Goal:** show how changing an input changes the prediction, and explain the change with two XAI tools (SHAP and LIME).

## Start the app
```
python demo_gui.py
```
(`vgsales.csv` must be in the same folder. The model trains in a few seconds, then the window opens.)

## How the app works
1. Choose Platform, Genre, Publisher, Year and a game title on the left.
2. Click **`▶ START`** (or press `Enter`). The first prediction becomes **PLAYER 1 – BASELINE**.
3. Change one input and click **`▶ START`** again. The window now compares **PLAYER 1 – BASELINE** vs **PLAYER 2 – CURRENT**: the probability change (in percentage points), the biggest boost/drag, and SHAP (top row) and LIME (bottom row) charts for both.
4. **`RESET BASELINE`** starts a new comparison. **`SAVE SNAPSHOT`** exports the figure as a PNG image for your slides.

## Script
**1. Set the scene (30 s).** "XGBoost predicts if a game sells ≥ 0.5 M copies. I will change one input and use SHAP and LIME to see why the prediction moves."

**2. Baseline.** Keep the defaults (PS3 · Action · Electronic Arts · 2010 · "Super Racer") and click Predict → **60.1%**. SHAP: Publisher (+0.9) and Platform (+0.8) are the main drivers.

**3. Experiment 1 – genre (90 s).** Change Genre to **Sports** → 57.4% (−2.7 pp). The Genre bar barely changes; publisher and platform still dominate in both SHAP and LIME. "Genre is a weak lever for this model."

**4. Experiment 2 – platform + publisher (120 s).** Reset, predict the baseline again, then set Platform = **Wii** and Publisher = **Nintendo** → 61.7% (+1.6 pp). The PS3 bonus disappears and the EA bonus is replaced by a larger Nintendo bonus, so the effects cancel. Alone, Wii gives −16 pp and Nintendo +13 pp: the effects are not additive (an interaction).

**5. Audience idea (60 s).** Try Platform = PC (−43 pp), Publisher = Other (−41 pp), or a title with a number such as "Super Racer 2" (+11 pp).

**6. Explain, don't just show (30 s).** "SHAP is exact and deterministic. LIME is a noisy local approximation (it agrees with SHAP on about 92% of signs). Both explain the model, not real-world causes."

## Troubleshooting
* `No module named tkinter`: reinstall Python from python.org with the "tcl/tk" option ticked (standard on Windows). On Linux: `sudo apt install python3-tk`.
* Window doesn't open: check the terminal for errors, and confirm the packages from `requirements.txt` are installed.
* Backup: show `figures/whatif_effects.png` and `figures/shap_vs_lime_tp_hit.png` (or export a snapshot in advance via **SAVE SNAPSHOT**).

## Likely questions
* *Why do LIME and SHAP sometimes disagree?* LIME fits a local linear model on random samples (noisy, R² ≈ 0.33); SHAP computes exact Shapley values.
* *Does "Nintendo" cause sales?* No. It is what the model relies on; marketing and franchise strength are not in the data.
* *Why is recall low?* Many modest hits cannot be predicted from these 7 features.
