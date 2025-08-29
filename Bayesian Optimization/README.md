Bayesian Optimization — Flight Delays

What this is
A clean, reproducible notebook that uses a Gaussian‑process Bayesian optimization loop to tune a gradient boosting classifier on the classic flight delays dataset. The code prefers LightGBM; if LightGBM isn’t available, it falls back to XGBoost with parallel hyperparameters. The end of the notebook exports a predictions.csv you can submit or score downstream.

Why BO here
Random and grid search spend time in low‑value parts of the space. BO models the objective and targets new trials where improvement is likely, which gets strong settings with fewer fits.

How to run
1) Clone the repo or download this folder.
2) Optional: pip install -U lightgbm xgboost scikit-learn pandas numpy matplotlib
3) Open Bayesian_Optimization_LightGBM_COMPLETED.ipynb and run all.
4) The notebook writes predictions.csv in the project root.

Files
• Bayesian_Optimization_LightGBM_COMPLETED.ipynb — the full workflow
• data/flight_delays_train.csv — training set
• data/flight_delays_test.csv — test set
• figures/ — convergence and top‑features plots
• predictions.csv — created by the notebook
• requirements.txt — pinned libs

Implementation notes
• Features are one‑hot encoded for high‑cardinality categoricals.
• Objective is 3‑fold ROC AUC on a 10k training subset during search for speed.
• Search space covers learning_rate, depth/leaves, n_estimators, subsample, colsample_bytree, and a child count/weight term.
• After BO, the best configuration is retrained on an 80/20 split and evaluated (ROC AUC and accuracy).

Extending
• Swap in real LightGBM by installing lightgbm; the notebook detects it automatically.
• Increase the subset size and iterations for even better settings.
• Add monotonic constraints if you want more structure on the model.