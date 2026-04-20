import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl

DEFAULT_PARAMS = {
    "avg_rating": {
        "low":    [1.0, 1.0, 4.0, 6.0],   # trapmf
        "medium": [4.0, 5.5, 7.0],         # trimf
        "high":   [6.0, 8.0, 10.0, 10.0],  # trapmf
    },
    "popularity": {
        "low":    [0.0, 0.0, 0.2, 0.4],
        "medium": [0.2, 0.5, 0.8],
        "high":   [0.6, 0.8, 1.0, 1.0],
    },
    "genre_match": {
        "low":    [0.0, 0.0, 0.2, 0.4],
        "medium": [0.2, 0.5, 0.8],
        "high":   [0.6, 0.8, 1.0, 1.0],
    },
    "score": {
        "not_recommended": [0, 0, 20, 35],
        "maybe":           [25, 45, 55, 70],
        "recommended":     [60, 80, 100, 100],
    },
}

def _build_mf(universe, params):
    """Build MF array from params (trapmf=4 pts, trimf=3 pts)."""
    if len(params) == 4:
        return fuzz.trapmf(universe, params)
    elif len(params) == 3:
        return fuzz.trimf(universe, params)
    raise ValueError(f"Unknown MF shape: {params}")


def build_fis(params=None):
    """
    Build and return a Mamdani FIS with given params.
    params: dict matching DEFAULT_PARAMS structure (or None → use defaults)
    Returns: (simulation, antecedents, consequent)
    """
    if params is None:
        params = DEFAULT_PARAMS

    rating_u     = np.linspace(1, 10, 500)
    popularity_u = np.linspace(0, 1, 500)
    genre_u      = np.linspace(0, 1, 500)
    score_u      = np.linspace(0, 100, 500)

    rating     = ctrl.Antecedent(rating_u, "avg_rating")
    popularity = ctrl.Antecedent(popularity_u, "popularity")
    genre      = ctrl.Antecedent(genre_u, "genre_match")
    score      = ctrl.Consequent(score_u, "recommendation_score")

    for term, p in params["avg_rating"].items():
        rating[term] = _build_mf(rating_u, p)

    for term, p in params["popularity"].items():
        popularity[term] = _build_mf(popularity_u, p)

    for term, p in params["genre_match"].items():
        genre[term] = _build_mf(genre_u, p)

    for term, p in params["score"].items():
        score[term] = _build_mf(score_u, p)

    score.defuzzify_method = "centroid"

    rules = [
        # Strong positive signals
        ctrl.Rule(rating["high"] & genre["high"],                       score["recommended"]),
        ctrl.Rule(rating["high"] & popularity["high"],                  score["recommended"]),
        ctrl.Rule(rating["high"] & genre["medium"] & popularity["high"],score["recommended"]),

        # Medium signals → maybe
        ctrl.Rule(rating["medium"] & genre["high"],                     score["recommended"]),
        ctrl.Rule(rating["medium"] & genre["medium"],                   score["maybe"]),
        ctrl.Rule(rating["medium"] & popularity["medium"],              score["maybe"]),
        ctrl.Rule(rating["high"] & genre["low"] & popularity["low"],    score["maybe"]),
        ctrl.Rule(rating["high"] & genre["low"] & popularity["medium"], score["maybe"]),
        ctrl.Rule(rating["high"] & genre["medium"] & popularity["low"], score["maybe"]),
        ctrl.Rule(rating["high"] & genre["medium"] & popularity["medium"], score["maybe"]),

        # Low rating dominates
        ctrl.Rule(rating["low"] & genre["low"],                         score["not_recommended"]),
        ctrl.Rule(rating["low"] & popularity["low"],                    score["not_recommended"]),
        ctrl.Rule(rating["low"] & genre["medium"],                      score["not_recommended"]),
        ctrl.Rule(rating["low"] & genre["high"] & popularity["high"],   score["maybe"]),

        # Edge: high genre match but low popularity/rating
        ctrl.Rule(genre["high"] & rating["low"],                        score["not_recommended"]),
        ctrl.Rule(genre["low"] & popularity["low"] & rating["medium"],  score["not_recommended"]),
    ]

    fis_ctrl = ctrl.ControlSystem(rules)
    sim      = ctrl.ControlSystemSimulation(fis_ctrl)

    return sim, (rating, popularity, genre), score


def predict(avg_rating, popularity, genre_match, params=None):
    """
    Predict recommendation score for a single input.
    Returns float in [0, 100].
    """
    sim, _, _ = build_fis(params)
    sim.input["avg_rating"]   = float(np.clip(avg_rating, 1, 10))
    sim.input["popularity"]   = float(np.clip(popularity, 0, 1))
    sim.input["genre_match"]  = float(np.clip(genre_match, 0, 1))
    sim.compute()
    return sim.output["recommendation_score"]


def predict_batch(df, genre_cols, preferred_genres, params=None):
    """
    Predict for all rows in df.
    Returns df with 'genre_match' and 'fuzzy_score' columns added.
    """
    from utils.data_loader import get_genre_match

    df = df.copy()
    df["genre_match"] = df.apply(
        lambda r: get_genre_match(r, preferred_genres, genre_cols), axis=1
    )

    sim, _, _ = build_fis(params)
    scores = []
    for _, row in df.iterrows():
        try:
            sim.input["avg_rating"]  = float(np.clip(row["avg_rating"], 1, 10))
            sim.input["popularity"]  = float(np.clip(row["popularity"], 0, 1))
            sim.input["genre_match"] = float(np.clip(row["genre_match"], 0, 1))
            sim.compute()
            scores.append(sim.output["recommendation_score"])
        except Exception:
            scores.append(np.nan)
    df["fuzzy_score"] = scores
    return df


def score_label(score):
    if score >= 60:
        return "Recommended"
    elif score >= 35:
        return "Maybe"
    else:
        return "Not Recommended"
