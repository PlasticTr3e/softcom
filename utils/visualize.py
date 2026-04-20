import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import skfuzzy as fuzz


PALETTE = {
    "manual": "#4C9BE8",
    "ga":     "#F4845F",
    "ann":    "#6AC48A",
    "bg":     "#0F1117",
    "card":   "#1A1D27",
    "text":   "#E8EAF0",
}


def _mf_array(universe, params):
    if len(params) == 4:
        return fuzz.trapmf(universe, params)
    elif len(params) == 3:
        return fuzz.trimf(universe, params)
    raise ValueError


def plot_mf_comparison(var_name, manual_params, ga_params=None, ann_params=None):
    """
    Plot membership functions for a given input variable across 3 param sets.
    Returns matplotlib figure.
    """
    if var_name == "avg_rating":
        universe = np.linspace(1, 10, 500)
        xlabel   = "Rating (1-10)"
    else:
        universe = np.linspace(0, 1, 500)
        xlabel   = var_name.replace("_", " ").title()

    terms = list(manual_params[var_name].keys())
    n_terms = len(terms)

    fig, axes = plt.subplots(1, n_terms, figsize=(5 * n_terms, 4),
                             facecolor=PALETTE["bg"])
    if n_terms == 1:
        axes = [axes]

    for ax, term in zip(axes, terms):
        ax.set_facecolor(PALETTE["card"])
        ax.tick_params(colors=PALETTE["text"])
        ax.xaxis.label.set_color(PALETTE["text"])
        ax.yaxis.label.set_color(PALETTE["text"])
        ax.title.set_color(PALETTE["text"])
        for spine in ax.spines.values():
            spine.set_edgecolor("#2E3145")

        mf_m = _mf_array(universe, manual_params[var_name][term])
        ax.plot(universe, mf_m, color=PALETTE["manual"], lw=2.5, label="Manual")
        ax.fill_between(universe, mf_m, alpha=0.15, color=PALETTE["manual"])

        if ga_params:
            mf_g = _mf_array(universe, ga_params[var_name][term])
            ax.plot(universe, mf_g, color=PALETTE["ga"], lw=2.5,
                    linestyle="--", label="GA Tuned")
            ax.fill_between(universe, mf_g, alpha=0.1, color=PALETTE["ga"])

        if ann_params:
            mf_a = _mf_array(universe, ann_params[var_name][term])
            ax.plot(universe, mf_a, color=PALETTE["ann"], lw=2.5,
                    linestyle=":", label="ANN Tuned")
            ax.fill_between(universe, mf_a, alpha=0.1, color=PALETTE["ann"])

        ax.set_title(f"{term.upper()}", fontsize=11, fontweight="bold", pad=8)
        ax.set_xlabel(xlabel, fontsize=9)
        ax.set_ylabel("Membership", fontsize=9)
        ax.set_ylim(-0.05, 1.15)
        ax.legend(fontsize=8, facecolor=PALETTE["card"], labelcolor=PALETTE["text"],
                  framealpha=0.8)
        ax.grid(True, alpha=0.15, color="#2E3145")

    fig.suptitle(
        f"MF Comparison — {var_name.replace('_', ' ').title()}",
        color=PALETTE["text"], fontsize=13, fontweight="bold", y=1.02
    )
    plt.tight_layout()
    return fig


def plot_ga_convergence(history):
    """
    Plot GA convergence: best fitness and mean fitness per generation.
    Returns matplotlib figure.
    """
    gens  = [h[0] for h in history]
    bests = [h[1] for h in history]
    means = [h[2] for h in history]

    fig, ax = plt.subplots(figsize=(8, 4), facecolor=PALETTE["bg"])
    ax.set_facecolor(PALETTE["card"])

    ax.plot(gens, [-b for b in bests], color=PALETTE["ga"],   lw=2, label="Best MSE")
    ax.plot(gens, [-m for m in means], color=PALETTE["manual"], lw=1.5,
            linestyle="--", label="Mean MSE", alpha=0.8)

    ax.set_xlabel("Generation", color=PALETTE["text"])
    ax.set_ylabel("MSE", color=PALETTE["text"])
    ax.set_title("GA Convergence", color=PALETTE["text"], fontweight="bold")
    ax.tick_params(colors=PALETTE["text"])
    for spine in ax.spines.values():
        spine.set_edgecolor("#2E3145")
    ax.legend(facecolor=PALETTE["card"], labelcolor=PALETTE["text"])
    ax.grid(True, alpha=0.15, color="#2E3145")
    plt.tight_layout()
    return fig


def plot_score_comparison(titles, scores_manual, scores_ga=None, scores_ann=None, top_n=15):
    """
    Horizontal bar chart comparing scores across methods for top_n movies.
    Returns plotly figure.
    """
    # Sort by manual score
    idx = np.argsort(scores_manual)[::-1][:top_n]
    t = [titles[i] for i in idx]
    sm = [scores_manual[i] for i in idx]

    traces = [go.Bar(name="Manual FIS", x=sm, y=t, orientation="h",
                     marker_color=PALETTE["manual"])]
    if scores_ga is not None:
        sg = [scores_ga[i] for i in idx]
        traces.append(go.Bar(name="GA Tuned", x=sg, y=t, orientation="h",
                             marker_color=PALETTE["ga"]))
    if scores_ann is not None:
        sa = [scores_ann[i] for i in idx]
        traces.append(go.Bar(name="ANN Tuned", x=sa, y=t, orientation="h",
                             marker_color=PALETTE["ann"]))

    fig = go.Figure(traces)
    fig.update_layout(
        barmode="group",
        title="Top Movie Scores — Method Comparison",
        paper_bgcolor=PALETTE["bg"],
        plot_bgcolor=PALETTE["card"],
        font=dict(color=PALETTE["text"]),
        height=max(400, top_n * 28),
        legend=dict(bgcolor=PALETTE["card"]),
        margin=dict(l=200, r=20, t=50, b=40),
        xaxis=dict(range=[0, 100], gridcolor="#2E3145"),
        yaxis=dict(autorange="reversed"),
    )
    return fig


def plot_mse_bar(results_dict):
    """
    Bar chart of MSE/RMSE per method.
    results_dict: {"Manual FIS": mse, "GA Tuned": mse, "ANN Tuned": mse}
    Returns plotly figure.
    """
    methods = list(results_dict.keys())
    mses    = [results_dict[m] for m in methods]
    colors  = [PALETTE["manual"], PALETTE["ga"], PALETTE["ann"]][:len(methods)]

    fig = go.Figure(go.Bar(
        x=methods, y=mses, marker_color=colors,
        text=[f"{v:.2f}" for v in mses], textposition="outside"
    ))
    fig.update_layout(
        title="MSE Comparison Across Methods",
        yaxis_title="MSE",
        paper_bgcolor=PALETTE["bg"],
        plot_bgcolor=PALETTE["card"],
        font=dict(color=PALETTE["text"]),
        height=350,
        yaxis=dict(gridcolor="#2E3145"),
    )
    return fig


def plot_radar(manual_score, ga_score, ann_score, categories=("Rating\nSensitivity",
               "Popularity\nWeight", "Genre\nAlignment",
               "Overall\nAccuracy", "Interpretability")):
    """
    Radar/spider chart comparing three methods on qualitative axes.
    Scores are illustrative (based on MSE + human interpretation).
    Returns matplotlib figure.
    """
    N = len(categories)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    def norm_score(s, lo=0, hi=100):
        return s / hi

    m = norm_score(manual_score)
    g = norm_score(ga_score)
    a = norm_score(ann_score)

    interp = [0.95, 0.85, 0.90, m, 0.95]
    ga_vals = [0.80, 0.88, 0.85, g, 0.60]
    ann_vals = [0.70, 0.82, 0.88, a, 0.40]

    interp  += interp[:1]
    ga_vals  += ga_vals[:1]
    ann_vals += ann_vals[:1]

    fig, ax = plt.subplots(figsize=(5, 5), subplot_kw=dict(polar=True),
                            facecolor=PALETTE["bg"])
    ax.set_facecolor(PALETTE["card"])

    ax.plot(angles, interp,  color=PALETTE["manual"], lw=2, label="Manual FIS")
    ax.fill(angles, interp,  color=PALETTE["manual"], alpha=0.15)
    ax.plot(angles, ga_vals, color=PALETTE["ga"],     lw=2, label="GA Tuned", linestyle="--")
    ax.fill(angles, ga_vals, color=PALETTE["ga"],     alpha=0.12)
    ax.plot(angles, ann_vals,color=PALETTE["ann"],    lw=2, label="ANN Tuned", linestyle=":")
    ax.fill(angles, ann_vals,color=PALETTE["ann"],    alpha=0.12)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, color=PALETTE["text"], fontsize=9)
    ax.set_yticklabels([])
    ax.tick_params(colors=PALETTE["text"])
    ax.grid(color="#2E3145", alpha=0.5)
    ax.set_title("Method Comparison", color=PALETTE["text"],
                 fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1),
              facecolor=PALETTE["card"], labelcolor=PALETTE["text"], fontsize=8)
    return fig
