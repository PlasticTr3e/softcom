from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error
from utils.data_loader import get_genre_match
from models.fuzzy import DEFAULT_PARAMS, build_fis
from joblib import Parallel, delayed
import copy
import numpy as np

def train_ann(X_train, y_train, hidden_layers=(64, 32), max_iter=500, random_state=42):
    """
    Train MLP on (avg_rating, popularity, genre_match) → recommendation_score.
    Returns (model, scaler_X, scaler_y).
    """
    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()

    X_scaled = scaler_X.fit_transform(X_train)
    y_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).ravel()

    model = MLPRegressor(
        hidden_layer_sizes=hidden_layers,
        activation="relu",
        solver="adam",
        max_iter=max_iter,
        random_state=random_state,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=20,
        verbose=False,
    )
    model.fit(X_scaled, y_scaled)
    return model, scaler_X, scaler_y


def ann_predict(model, scaler_X, scaler_y, avg_rating, popularity, genre_match):
    """Predict recommendation_score using trained ANN."""
    X = np.array([[avg_rating, popularity, genre_match]])
    X_scaled = scaler_X.transform(X)
    y_scaled = model.predict(X_scaled)
    y = scaler_y.inverse_transform(y_scaled.reshape(-1, 1)).ravel()
    return float(np.clip(y[0], 0, 100))


def ann_predict_batch(model, scaler_X, scaler_y, X):
    """Predict for 2D array X shape (n, 3)."""
    X_scaled = scaler_X.transform(X)
    y_scaled = model.predict(X_scaled)
    y = scaler_y.inverse_transform(y_scaled.reshape(-1, 1)).ravel()
    return np.clip(y, 0, 100)

def _evaluate_candidate(candidate, X_syn, y_ann):
    try:
        sim, _, _ = build_fis(candidate)
        y_fis_cand = []
        for r, p, g in X_syn:
            sim.input["avg_rating"]   = float(np.clip(r, 1, 10))
            sim.input["popularity"]   = float(np.clip(p, 0, 1))
            sim.input["genre_match"]  = float(np.clip(g, 0, 1))
            sim.compute()
            y_fis_cand.append(sim.output["recommendation_score"])
        mse_cand = mean_squared_error(y_ann, np.array(y_fis_cand))
        return (mse_cand, candidate)
    except Exception:
        return (1e6, candidate)

def tune_mf_with_ann(model, scaler_X, scaler_y, n_samples=200):
    """
    Use ANN to generate a synthetic dataset, then optimize MF parameters
    to align the FIS output with ANN output.
    
    Returns: (best_params, mse_improvement_info)
    """
    # Sample a grid of inputs
    rng = np.random.default_rng(seed=0)
    avg_ratings   = rng.uniform(1, 10, n_samples)
    popularities  = rng.uniform(0, 1, n_samples)
    genre_matches = rng.uniform(0, 1, n_samples)
    X_syn = np.column_stack([avg_ratings, popularities, genre_matches])

    # ANN predictions as "target"
    y_ann = ann_predict_batch(model, scaler_X, scaler_y, X_syn)

    # Current FIS MSE (with default params)
    y_fis_default = []
    try:
        sim_def, _, _ = build_fis(DEFAULT_PARAMS)
        for r, p, g in X_syn:
            sim_def.input["avg_rating"]   = float(np.clip(r, 1, 10))
            sim_def.input["popularity"]   = float(np.clip(p, 0, 1))
            sim_def.input["genre_match"]  = float(np.clip(g, 0, 1))
            sim_def.compute()
            y_fis_default.append(sim_def.output["recommendation_score"])
    except Exception:
        y_fis_default = [50.0] * len(X_syn)
        
    mse_before = mean_squared_error(y_ann, np.array(y_fis_default))

    # gradient-free search to tune MF params
    # Perturbation-based approach: shift MF center/width parameters
    best_params = copy.deepcopy(DEFAULT_PARAMS)
    best_mse    = mse_before

    # Tuning candidates: shift key inflection points
    shift_candidates = [-0.8, -0.4, -0.2, 0, 0.2, 0.4, 0.8]
    scale_candidates = [0.8, 0.9, 1.0, 1.1, 1.2]

    # Pre-generate all parameter candidates
    candidates = []
    for shift in shift_candidates:
        for scale in scale_candidates:
            candidates.append(_apply_shift_scale(DEFAULT_PARAMS, shift, scale))

    results = Parallel(n_jobs=-1)(
        delayed(_evaluate_candidate)(cand, X_syn, y_ann) for cand in candidates
    )

    best_result = min(results, key=lambda x: x[0])
    if best_result[0] < best_mse:
        best_mse = best_result[0]
        best_params = best_result[1]

    mse_after = best_mse
    info = {
        "mse_before": mse_before,
        "mse_after":  mse_after,
        "improvement": mse_before - mse_after,
        "pct_improvement": ((mse_before - mse_after) / mse_before * 100) if mse_before > 0 else 0.0,
    }
    return best_params, info


def _apply_shift_scale(params, shift, scale):
    """
    Apply a global shift+scale to input MF parameters (not output MFs).
    Used as simple perturbation for tuning.
    """
    new_params = copy.deepcopy(params)
    for var in ["avg_rating", "popularity", "genre_match"]:
        for term in new_params[var]:
            p = new_params[var][term]
            if var == "avg_rating":
                lo, hi = 1.0, 10.0
            else:
                lo, hi = 0.0, 1.0
            if len(p) == 4:
                new_params[var][term] = [
                    float(np.clip(p[0] * scale + shift * (hi - lo) * 0.1, lo, hi)),
                    float(np.clip(p[1] * scale + shift * (hi - lo) * 0.1, lo, hi)),
                    float(np.clip(p[2] * scale + shift * (hi - lo) * 0.1, lo, hi)),
                    float(np.clip(p[3] * scale + shift * (hi - lo) * 0.1, lo, hi)),
                ]
                new_params[var][term].sort()
            elif len(p) == 3:
                new_params[var][term] = [
                    float(np.clip(p[0] * scale + shift * (hi - lo) * 0.1, lo, hi)),
                    float(np.clip(p[1] * scale + shift * (hi - lo) * 0.1, lo, hi)),
                    float(np.clip(p[2] * scale + shift * (hi - lo) * 0.1, lo, hi)),
                ]
                new_params[var][term].sort()
    return new_params

def prepare_training_data(df, preferred_genres, genre_cols):
    """
    Build X (n,3) and y (n,) from movie DataFrame.
    y = FIS output using default params (as ground-truth proxy).
    """

    X_rows, y_rows = [], []
    sim, _, _ = build_fis(DEFAULT_PARAMS)

    for _, row in df.iterrows():
        gm  = get_genre_match(row, preferred_genres, genre_cols)
        try:
            sim.input["avg_rating"] = float(np.clip(row["avg_rating"], 1, 10))
            sim.input["popularity"] = float(np.clip(row["popularity"], 0, 1))
            sim.input["genre_match"] = float(np.clip(gm, 0, 1))
            sim.compute()
            score = sim.output["recommendation_score"]
            X_rows.append([row["avg_rating"], row["popularity"], gm])
            y_rows.append(score)
        except Exception:
            continue
    return np.array(X_rows), np.array(y_rows)
