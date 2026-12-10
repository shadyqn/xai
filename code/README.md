# XAI Course Project – Part A (Video Game Sales)

Predict whether a video game sells ≥ 0.5 M copies and explain the model with **SHAP** and **LIME**
(plus permutation importance and an intrinsic logistic-regression baseline).

## Files
| File | Purpose |
|---|---|
| `XAI_PartA_VideoGameSales.ipynb` | Full Part A implementation: code, comments, explanations, and outputs (already executed) |
| `XAI_PartA_VideoGameSales_Short.ipynb` | Compact summary notebook for quick walkthroughs |
| `demo_gui.py` | Interactive live-demo app (Tkinter "HIT-O-METER"): pick inputs, see prediction + SHAP + LIME |
| `DEMO_GUIDE.md` | Step-by-step script for the live demonstration |
| `vgsales.csv` | Dataset (Kaggle "Video Game Sales") |
| `requirements.txt` | Python packages |
| `figures/` | Plots produced by the notebook |
| `../XAI_Course_Project_Report.pdf` | Combined project report (Part A + Part B Case Studies 1 & 2) |
| `../XAI_Course_Project_Presentation.pptx` | 13-slide course project presentation (Part A + Part B) |

## Reproduce (Windows PowerShell)
```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m jupyter notebook XAI_PartA_VideoGameSales.ipynb   # Run > Run All Cells
.venv\Scripts\python.exe demo_gui.py                                          # live demo app
```
(Linux/Mac: `source .venv/bin/activate`, then the same commands with `python`.)
Keep `vgsales.csv` in the same folder as the notebook. Seeds are fixed (`SEED = 42`), so results are reproducible.
Run time: about 2–4 minutes (the LIME agreement and stability studies take the longest).
