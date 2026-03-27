# Q3: Ethical Auditing & Privacy-Preserving Fair Speech Model
---

### Folder Contents
- `audit.ipynb` -- code realted to audit process
- `privacymodule.py` -- contains privacymodule code which is used in p_demo.ipynb notebook
- `pp_demo.ipynb` -- generates `examples/` (original/transformed audio files) and also evaluates the generated audio files using FAD evaluation metric
- `train_fair.ipynb` -- trains fair model and also contains code related to evaluation(proxies)
- `audit_plots.pdf`  -- contains audit plots
- `examples/` -- all generated audio files
- `requirements.txt` -- contains required libraries
- `q3_report.pdf` -- Report file
---

### Requirements
Install uv packet manager and in the current directory i.e. Q_03 run these commands
```bash
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt
```
### How to Run (in order)
Run all notebooks by selecting the above created virtual environment as kernel and you can check the results
Make sure you run these notebooks on a GPU (T4 preferable)