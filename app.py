import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import streamlit as st
import numpy as np
import pandas as pd
import time

st.set_page_config(
    page_title="CineScope · Soft Computing",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.main-title {
    font-size: 2.2rem;
    font-weight: 700;
    margin-bottom: 0.2rem;
}
.subtitle {
    font-size: 1rem;
    opacity: 0.7;
    margin-bottom: 1.5rem;
}
.metric-card {
    background-color: var(--secondary-background-color);
    border: 1px solid rgba(128, 128, 128, 0.2);
    border-radius: 6px;
    padding: 1.2rem;
    text-align: center;
}
.metric-card .val {
    font-size: 1.8rem;
    font-weight: 600;
}
.metric-card .lbl {
    font-size: 0.75rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    opacity: 0.7;
    margin-top: 4px;
}
.section-header {
    font-size: 1.5rem;
    font-weight: 600;
    border-bottom: 1px solid rgba(128, 128, 128, 0.2);
    padding-bottom: 0.5rem;
    margin: 2rem 0 1rem 0;
}
.method-tag {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 4px;
    font-size: 0.75rem;
    font-weight: 500;
    background-color: var(--secondary-background-color);
    border: 1px solid rgba(128, 128, 128, 0.2);
}
</style>
""", unsafe_allow_html=True)


# ── Session State ─────────────────────────────────────────────────────────────
for key in ["df", "genre_cols", "data_loaded", "ga_params", "ga_history",
            "ann_model", "ann_scaler_X", "ann_scaler_y", "ann_params",
            "ann_info", "results_manual", "results_ga", "results_ann"]:
    if key not in st.session_state:
        st.session_state[key] = None

if "data_loaded" not in st.session_state or not st.session_state.data_loaded:
    st.session_state.data_loaded = False


# ── Header ────────────────────────────────────────────────────────────────────
st.markdown('<div class="main-title">CineScope</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Film Recommendation System · Performance Comparison Study</div>',
            unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 0 — INITIALIZATION & CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="section-header" style="margin-top: 1rem;">Setup & Context</div>', unsafe_allow_html=True)

with st.container():
    st.markdown("#### Dataset & Preferences")
    if st.button("Load MovieLens 100K", width="stretch"):
        with st.spinner("Downloading & processing MovieLens 100K..."):
            try:
                from utils.data_loader import get_dataset
                df, genre_cols = get_dataset()
                st.session_state.df         = df
                st.session_state.genre_cols = genre_cols
                st.session_state.data_loaded = True
                st.success(f"System initialized with {len(df):,} records.")
            except Exception as e:
                st.error(f"Error: {e}")

    if st.session_state.data_loaded:
        st.caption(f"{len(st.session_state.df):,} movies successfully loaded.")

    GENRE_LIST = [
        "Action", "Adventure", "Animation", "Children", "Comedy",
        "Crime", "Documentary", "Drama", "Fantasy", "Film-Noir",
        "Horror", "Musical", "Mystery", "Romance", "Sci-Fi",
        "Thriller", "War", "Western"
    ]
    preferred_genres = st.multiselect(
        "User Genre Preferences (Base Condition)",
        GENRE_LIST,
        default=["Drama", "Thriller"]
    )

st.divider()


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
with st.container():
    col1, col2 = st.columns([3, 2])
    with col1:
        st.markdown("""
        ### Performance Comparison Study
        This application acts as an interactive notebook to compare three approaches to film recommendation:

        | Stage | Method | Description |
        |---|---|---|
        | **1** | Manual FIS | Fuzzy rules designed manually (Mamdani) |
        | **2** | GA Tuning | Genetic Algorithm optimizing Membership Function parameters |
        | **3** | ANN Tuning | Neural Network aligning Membership Function with learned patterns |

        **Input Variables:**
        - `avg_rating` — Average user rating context (1-10)
        - `popularity` — Normalized scale of vote counts (0-1)
        - `genre_match` — Calculated genre alignment based on configured preferences (0-1)

        **Outputs:** Quantitative prediction (0-100) mapped to categorical boundaries (Not Recommended / Maybe / Recommended).
        """)

    with col2:
        st.markdown("""
        ### Usage
        1. Execute the **Load MovieLens 100K** procedure in the sidebar under Dataset
        2. Adjust preferred genre arrays for `genre_match` baseline
        3. Proceed to each sequential tab (**Stage 1** → **Stage 2** → **Stage 3**)
        4. Refer to the **Comparison** and **Ablation Study** tabs for empirical results
        """)

    if not st.session_state.data_loaded:
        st.info("Dataset absent in memory. Execute Load MovieLens 100K on the sidebar.")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — MANUAL FIS
# ══════════════════════════════════════════════════════════════════════════════
with st.container():
    st.markdown('<div class="section-header">Stage 1: Manual Fuzzy Inference System</div>',
                unsafe_allow_html=True)
    st.markdown('<span class="method-tag tag-manual">MAMDANI FIS</span> &nbsp; Human-defined Configuration',
                unsafe_allow_html=True)
    st.markdown("")

    with st.expander("View Rule Evaluation Map", expanded=False):
        st.markdown("""
        ```
        R1:  IF rating=HIGH   AND genre=HIGH                              → RECOMMENDED
        R2:  IF rating=HIGH   AND popularity=HIGH                         → RECOMMENDED
        R3:  IF rating=HIGH   AND genre=MEDIUM AND popularity=HIGH        → RECOMMENDED
        R4:  IF rating=MEDIUM AND genre=HIGH                              → RECOMMENDED
        R5:  IF rating=MEDIUM AND genre=MEDIUM                            → MAYBE
        R6:  IF rating=MEDIUM AND popularity=MEDIUM                       → MAYBE
        R7:  IF rating=HIGH   AND genre=LOW  AND popularity=LOW           → MAYBE
        R8:  IF rating=LOW    AND genre=LOW                               → NOT RECOMMENDED
        R9:  IF rating=LOW    AND popularity=LOW                          → NOT RECOMMENDED
        R10: IF rating=LOW    AND genre=MEDIUM                            → NOT RECOMMENDED
        R11: IF rating=LOW    AND genre=HIGH AND popularity=HIGH          → MAYBE
        R12: IF genre=HIGH    AND rating=LOW                              → NOT RECOMMENDED
        R13: IF genre=LOW     AND popularity=LOW AND rating=MEDIUM        → NOT RECOMMENDED
        ```
        """)

    # ── MF Visualization ──────────────────────────────────────────────────────
    st.markdown("#### Membership Functions Formulation")
    from models.fuzzy import DEFAULT_PARAMS
    from utils.visualize import plot_mf_comparison

    vcol1, vcol2, vcol3 = st.columns(3)
    for col, var in zip([vcol1, vcol2, vcol3],
                        ["avg_rating", "popularity", "genre_match"]):
        with col:
            fig = plot_mf_comparison(var, DEFAULT_PARAMS)
            st.pyplot(fig, width="stretch")
            plt = __import__("matplotlib.pyplot", fromlist=["close"])
            plt.close("all")

    st.markdown("---")

    # ── Single Prediction ─────────────────────────────────────────────────────
    st.markdown("#### Infer a Test Sample")
    c1, c2, c3 = st.columns(3)
    r_val  = c1.slider("Avg Rating",   1.0, 10.0, 7.5, 0.1, key="s1_r")
    p_val  = c2.slider("Popularity",   0.0,  1.0, 0.5, 0.01, key="s1_p")
    gm_val = c3.slider("Genre Match",  0.0,  1.0, 0.7, 0.01, key="s1_g")

    from models.fuzzy import predict, score_label
    try:
        score = predict(r_val, p_val, gm_val)
        label = score_label(score)
        
        # Display the automatic prediction calculation
        c4, c5 = st.columns(2)
        c4.metric(label="Predicted Score", value=f"{score:.2f}")
        c5.metric(label="Inference Category", value=label)
        
    except Exception as e:
        st.error(f"FIS computation fault: {e}")

    st.markdown("---")

    # ── Batch Prediction ──────────────────────────────────────────────────────
    st.markdown("#### Model Computation Across Primary Dataset")
    if not st.session_state.data_loaded:
        st.warning("Data loading required through the control panel.")
    else:
        if st.button("Execute Baseline Manual FIS", key="s1_batch"):
            from models.fuzzy import predict_batch, score_label
            df = st.session_state.df
            genre_cols = st.session_state.genre_cols

            progress = st.progress(0, text="Iterating across records...")
            results = predict_batch(df.head(300), genre_cols, preferred_genres)
            progress.progress(100, "Compute finished.")

            results = results.dropna(subset=["fuzzy_score"]).sort_values(
                "fuzzy_score", ascending=False
            )
            results["label"] = results["fuzzy_score"].apply(score_label)
            st.session_state.results_manual = results

        if st.session_state.results_manual is not None:
            res = st.session_state.results_manual
            c1, c2, c3 = st.columns(3)
            c1.metric("Recommended",     len(res[res["fuzzy_score"] >= 60]))
            c2.metric("Maybe",           len(res[(res["fuzzy_score"] >= 35) & (res["fuzzy_score"] < 60)]))
            c3.metric("Not Recommended", len(res[res["fuzzy_score"] < 35]))

            st.dataframe(
                res[["title", "avg_rating", "popularity", "genre_match", "fuzzy_score", "label"]
                   ].head(20).rename(columns={
                       "title": "Film", "avg_rating": "Rating",
                       "popularity": "Popularity", "genre_match": "Genre Match",
                       "fuzzy_score": "Score", "label": "Verdict"
                   }).reset_index(drop=True),
                width="stretch", height=400
            )


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — GA TUNING
# ══════════════════════════════════════════════════════════════════════════════
with st.container():
    st.markdown('<div class="section-header">Stage 2: Genetic Algorithm Optimization</div>',
                unsafe_allow_html=True)
    st.markdown('<span class="method-tag tag-ga">GA OPTIMIZATION</span> &nbsp; Search space modeling for MF parameters',
                unsafe_allow_html=True)
    st.markdown("")

    if not st.session_state.data_loaded:
        st.warning("Data loading required through the control panel.")
    else:
        st.markdown("#### Hyperparameter Configuration")
        c1, c2 = st.columns(2)
        pop_size   = c1.slider("Population", 5, 50, 10, step=5)
        n_gen      = c2.slider("Generations", 5, 50, 15, step=5)
        cross_rate = c1.slider("Crossover", 0.5, 1.0, 0.8, step=0.05)
        mut_rate   = c2.slider("Mutation", 0.01, 0.3, 0.1, step=0.01)

        if st.button("Execute Generator", key="s2_run"):
            from models.fuzzy import predict_batch, score_label, DEFAULT_PARAMS
            from models.ga_tuning import run_ga
            from utils.data_loader import get_genre_match

            df = st.session_state.df
            genre_cols = st.session_state.genre_cols

            # Build training data (subsample explicitly limited to 50 for performance constraints)
            sample = df.sample(min(50, len(df)), random_state=42)
            X_train, y_train = [], []
            for _, row in sample.iterrows():
                gm = get_genre_match(row, preferred_genres, genre_cols)
                try:
                    from models.fuzzy import predict as fis_pred
                    score = fis_pred(row["avg_rating"], row["popularity"], gm)
                    X_train.append([row["avg_rating"], row["popularity"], gm])
                    y_train.append(score)
                except Exception:
                    continue
            X_train = np.array(X_train)
            y_train = np.array(y_train)

            prog_bar  = st.progress(0)
            log_container = st.empty()
            log_lines = []

            def cb(gen, total, best, mean):
                prog_bar.progress(int(gen / total * 100))
                # Add a new line to the log instead of overwriting
                log_lines.append(f"[Generasi {gen:02d}/{total}] · Best MSE: {-best:7.2f} · Mean MSE: {-mean:7.2f}")
                
                # Show only top 10 recent lines if too long, or show all in a scrolling format
                # Using st.code to simulate a terminal/notebook block output log
                log_container.code("\n".join(log_lines), language="text")

            start = time.time()
            best_params, best_fit, history = run_ga(
                X_train, y_train,
                pop_size=pop_size, n_generations=n_gen,
                crossover_rate=cross_rate, mutation_rate=mut_rate,
                progress_callback=cb,
            )
            elapsed = time.time() - start
            log_lines.append(f"\n✅ Execution Completed ({elapsed:.1f}s) · Final Optimized MSE: {-best_fit:.2f}")
            log_container.code("\n".join(log_lines), language="text")

            st.session_state.ga_params  = best_params
            st.session_state.ga_history = history

            # Run batch
            results_ga = predict_batch(df.head(300), genre_cols, preferred_genres, best_params)
            results_ga = results_ga.dropna(subset=["fuzzy_score"]).sort_values("fuzzy_score", ascending=False)
            results_ga["label"] = results_ga["fuzzy_score"].apply(score_label)
            st.session_state.results_ga = results_ga

        if st.session_state.ga_params is not None:
            from utils.visualize import plot_mf_comparison, plot_ga_convergence, PALETTE
            from models.fuzzy import score_label

            st.markdown("#### 📈 MF Shift After GA Tuning")
            vcol1, vcol2, vcol3 = st.columns(3)
            for col, var in zip([vcol1, vcol2, vcol3],
                                ["avg_rating", "popularity", "genre_match"]):
                with col:
                    fig = plot_mf_comparison(var, DEFAULT_PARAMS, st.session_state.ga_params)
                    st.pyplot(fig, width="stretch")
                    import matplotlib.pyplot as plt_close
                    plt_close.close("all")

            st.markdown("#### 📉 Convergence Curve")
            fig_conv = plot_ga_convergence(st.session_state.ga_history)
            st.pyplot(fig_conv, width="stretch")
            import matplotlib.pyplot as plt_close
            plt_close.close("all")

            if st.session_state.results_ga is not None:
                res = st.session_state.results_ga
                c1, c2, c3 = st.columns(3)
                c1.metric("Recommended",     len(res[res["fuzzy_score"] >= 60]))
                c2.metric("Maybe",           len(res[(res["fuzzy_score"] >= 35) & (res["fuzzy_score"] < 60)]))
                c3.metric("Not Recommended", len(res[res["fuzzy_score"] < 35]))

                st.dataframe(
                    res[["title", "avg_rating", "popularity", "genre_match", "fuzzy_score", "label"]
                       ].head(20).rename(columns={
                           "title": "Film", "avg_rating": "Rating",
                           "popularity": "Popularity", "genre_match": "Genre Match",
                           "fuzzy_score": "Score", "label": "Verdict"
                       }).reset_index(drop=True),
                    width="stretch", height=400
                )


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — ANN TUNING
# ══════════════════════════════════════════════════════════════════════════════
with st.container():
    st.markdown('<div class="section-header">Stage 3 · ANN Tuning</div>',
                unsafe_allow_html=True)
    st.markdown('<span class="method-tag tag-ann">NEURAL NETWORK</span> &nbsp; MLP-guided MF parameter optimization',
                unsafe_allow_html=True)
    st.markdown("")

    if not st.session_state.data_loaded:
        st.warning("Data loading required through the control panel.")
    else:
        st.markdown("#### Hyperparameter Configuration")
        sc1, sc2 = st.columns(2)
        hidden_1 = sc1.select_slider("Hidden 1", [16, 32, 64, 128], value=64)
        hidden_2 = sc2.select_slider("Hidden 2", [8, 16, 32, 64], value=32)
        max_iter = st.slider("Max Epochs", 100, 1000, 300, step=50)

        if st.button("Train ANN & Tune FIS", key="s3_run"):
            from models.ann_tuning import prepare_training_data, train_ann, tune_mf_with_ann
            from models.fuzzy import predict_batch, score_label

            df         = st.session_state.df
            genre_cols = st.session_state.genre_cols

            with st.spinner("Preparing training data..."):
                X_train, y_train = prepare_training_data(
                    df.sample(min(200, len(df)), random_state=42),
                    preferred_genres, genre_cols
                )

            with st.spinner(f"Training MLP ({hidden_1}, {hidden_2})..."):
                model, scaler_X, scaler_y = train_ann(
                    X_train, y_train,
                    hidden_layers=(hidden_1, hidden_2),
                    max_iter=max_iter
                )
                st.session_state.ann_model    = model
                st.session_state.ann_scaler_X = scaler_X
                st.session_state.ann_scaler_y = scaler_y

            with st.spinner("Tuning MF parameters via ANN..."):
                ann_params, info = tune_mf_with_ann(model, scaler_X, scaler_y)
                st.session_state.ann_params = ann_params
                st.session_state.ann_info   = info

            with st.spinner("Applying ANN-tuned params..."):
                results_ann = predict_batch(df.head(300), genre_cols, preferred_genres, ann_params)
                results_ann = results_ann.dropna(subset=["fuzzy_score"]).sort_values(
                    "fuzzy_score", ascending=False)
                results_ann["label"] = results_ann["fuzzy_score"].apply(score_label)
                st.session_state.results_ann = results_ann

            st.success("ANN training & tuning complete!")

        if st.session_state.ann_params is not None:
            from utils.visualize import plot_mf_comparison
            from models.fuzzy import score_label, DEFAULT_PARAMS

            info = st.session_state.ann_info
            c1, c2, c3 = st.columns(3)
            c1.metric("MSE Before Tuning", f"{info['mse_before']:.2f}")
            c2.metric("MSE After Tuning",  f"{info['mse_after']:.2f}")
            c3.metric("Improvement",       f"{info['pct_improvement']:.1f}%")

            st.markdown("#### MF Shift After ANN Tuning")
            vcol1, vcol2, vcol3 = st.columns(3)
            for col, var in zip([vcol1, vcol2, vcol3],
                                ["avg_rating", "popularity", "genre_match"]):
                with col:
                    fig = plot_mf_comparison(
                        var, DEFAULT_PARAMS,
                        ga_params=st.session_state.ga_params,
                        ann_params=st.session_state.ann_params
                    )
                    st.pyplot(fig, width="stretch")
                    import matplotlib.pyplot as plt_close
                    plt_close.close("all")

            # ANN learning curve
            if st.session_state.ann_model is not None:
                model = st.session_state.ann_model
                if hasattr(model, "loss_curve_"):
                    import plotly.graph_objects as go
                    fig_lc = go.Figure()
                    fig_lc.add_trace(go.Scatter(
                        y=model.loss_curve_, mode="lines", name="Train Loss",
                        line=dict(color="#6AC48A", width=2)
                    ))
                    if hasattr(model, "validation_scores_") and model.validation_scores_:
                        fig_lc.add_trace(go.Scatter(
                            y=[-v for v in model.validation_scores_], mode="lines",
                            name="Val Loss", line=dict(color="#A78BFA", width=2, dash="dash")
                        ))
                    fig_lc.update_layout(
                        title="ANN Learning Curve",
                        xaxis_title="Iteration", yaxis_title="Loss",
                        paper_bgcolor="#0F1117", plot_bgcolor="#1A1D27",
                        font=dict(color="#E8EAF0"), height=300,
                        legend=dict(bgcolor="#1A1D27")
                    )
                    st.plotly_chart(fig_lc, width="stretch")

            if st.session_state.results_ann is not None:
                res = st.session_state.results_ann
                c1, c2, c3 = st.columns(3)
                c1.metric("Recommended",     len(res[res["fuzzy_score"] >= 60]))
                c2.metric("Maybe",           len(res[(res["fuzzy_score"] >= 35) & (res["fuzzy_score"] < 60)]))
                c3.metric("Not Recommended", len(res[res["fuzzy_score"] < 35]))

                st.dataframe(
                    res[["title", "avg_rating", "popularity", "genre_match", "fuzzy_score", "label"]
                       ].head(20).rename(columns={
                           "title": "Film", "avg_rating": "Rating",
                           "popularity": "Popularity", "genre_match": "Genre Match",
                           "fuzzy_score": "Score", "label": "Verdict"
                       }).reset_index(drop=True),
                    width="stretch", height=400
                )


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — COMPARISON
# ══════════════════════════════════════════════════════════════════════════════
with st.container():
    st.markdown('<div class="section-header">Comparative Analysis</div>',
                unsafe_allow_html=True)

    r_manual = st.session_state.results_manual
    r_ga     = st.session_state.results_ga
    r_ann    = st.session_state.results_ann

    if r_manual is None:
        st.info("Run at least Stage 1 to see comparison.")
    else:
        if 'show_comparison' not in st.session_state:
            st.session_state.show_comparison = False
            
        if st.button("Show Method Comparison", key="btn_compare"):
            st.session_state.show_comparison = True
            
        if st.session_state.show_comparison:
            # ── MSE comparison ────────────────────────────────────────────────────
            from sklearn.metrics import mean_squared_error
            from utils.visualize import plot_score_comparison, plot_mse_bar, plot_radar, PALETTE

            # Use manual score as pseudo ground truth for relative MSE
            common_ids = set(r_manual["movie_id"])
            if r_ga is not None:
                common_ids &= set(r_ga["movie_id"])
            if r_ann is not None:
                common_ids &= set(r_ann["movie_id"])

            base = r_manual[r_manual["movie_id"].isin(common_ids)].set_index("movie_id")
            mse_dict = {"Manual FIS": 0.0}

            if r_ga is not None:
                ga_df = r_ga[r_ga["movie_id"].isin(common_ids)].set_index("movie_id")
                mse_dict["GA Tuned"] = mean_squared_error(
                    base["fuzzy_score"], ga_df.loc[base.index, "fuzzy_score"]
                )
            if r_ann is not None:
                ann_df = r_ann[r_ann["movie_id"].isin(common_ids)].set_index("movie_id")
                mse_dict["ANN Tuned"] = mean_squared_error(
                    base["fuzzy_score"], ann_df.loc[base.index, "fuzzy_score"]
                )

            if len(mse_dict) > 1:
                st.plotly_chart(plot_mse_bar(mse_dict), width="stretch")

            # ── Score comparison chart ─────────────────────────────────────────────
            titles_m  = list(r_manual["title"].values)
            scores_m  = list(r_manual["fuzzy_score"].values)
            scores_g  = None
            scores_a  = None

            if r_ga is not None:
                merged = r_manual[["movie_id", "title", "avg_rating", "popularity", "genre_match", "fuzzy_score"]].merge(
                    r_ga[["movie_id", "fuzzy_score"]].rename(columns={"fuzzy_score": "ga_score"}),
                    on="movie_id", how="inner"
                )
                titles_m = list(merged["title"].values)
                scores_m = list(merged["fuzzy_score"].values)
                scores_g = list(merged["ga_score"].values)

            if r_ann is not None:
                if r_ga is not None:
                    base_df = merged.rename(columns={"fuzzy_score": "manual", "ga_score": "ga"})
                else:
                    base_df = r_manual[["movie_id", "title", "avg_rating", "popularity", "genre_match", "fuzzy_score"]].rename(columns={"fuzzy_score": "manual"})
                    base_df["ga"] = [np.nan] * len(base_df)

                ann_m = r_ann[["movie_id", "fuzzy_score"]].rename(columns={"fuzzy_score": "ann_score"})
                merged2 = base_df.merge(ann_m, on="movie_id", how="inner")
                titles_m = list(merged2["title"].values)
                scores_m = list(merged2["manual"].values)
                if scores_g:
                    scores_g = list(merged2["ga"].values)
                scores_a = list(merged2["ann_score"].values)

            st.plotly_chart(
                plot_score_comparison(titles_m, scores_m, scores_g, scores_a, top_n=20),
                width="stretch"
            )

            # ── Radar chart ───────────────────────────────────────────────────────
            def calculate_metrics(df, score_col="fuzzy_score"):
                if df is None or len(df) == 0:
                    return None
                
                r_corr = abs(df["avg_rating"].corr(df[score_col]))
                p_corr = abs(df["popularity"].corr(df[score_col]))
                g_corr = abs(df["genre_match"].corr(df[score_col]))
                
                r_corr = 0 if pd.isna(r_corr) else r_corr
                p_corr = 0 if pd.isna(p_corr) else p_corr
                g_corr = 0 if pd.isna(g_corr) else g_corr
                
                rec_cnt = len(df[df[score_col] >= 60])
                rec_rate = rec_cnt / len(df)
                
                spread = np.clip(df[score_col].std() / 25.0, 0, 1.0)
                
                return {
                    "rating_corr": r_corr,
                    "pop_corr": p_corr,
                    "genre_corr": g_corr,
                    "rec_rate": rec_rate,
                    "spread": spread
                }

            metrics_m = calculate_metrics(r_manual)
            metrics_g = calculate_metrics(merged if r_ga is not None else None, "ga_score")
            metrics_a = calculate_metrics(merged2 if r_ann is not None else None, "ann_score")

            col1, col2 = st.columns([1, 2])
            with col1:
                fig_radar = plot_radar(metrics_m, metrics_g, metrics_a)
                st.pyplot(fig_radar, width="stretch")
                import matplotlib.pyplot as plt_close
                plt_close.close("all")
            with col2:
                st.markdown("#### Conclusion")
                st.markdown("""
                | Scenario | Recommended Method |
                |---|---|
                | Domain knowledge tersedia & interpretability penting | **Manual FIS** |
                | Data tersedia, ingin optimalkan MF tanpa deep learning | **GA Tuning** |
                | Data besar, pola kompleks, akurasi prioritas | **ANN Tuning** |
                | Production system dengan real-time constraint | **GA Tuned FIS** |

                **Analisis Pergeseran Kurva:**
                GA menggeser parameter MF untuk meminimalkan MSE pada data latih.
                Pergeseran ini mencerminkan data-driven adjustment terhadap intuisi manusia.
                ANN melakukan adjustment yang lebih halus berdasarkan learned patterns dari MLP.
                """)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 5 — ABLATION STUDY
# ══════════════════════════════════════════════════════════════════════════════
with st.container():
    st.markdown('<div class="section-header">Ablation Study · GA Parameter Experiments</div>',
                unsafe_allow_html=True)

    if not st.session_state.data_loaded:
        st.warning("Load dataset first.")
    else:
        st.markdown("""
        Eksperimen ini menguji pengaruh **Population Size** dan **Jumlah Generasi**
        terhadap konvergensi GA dan kualitas solusi akhir.
        """)

        if st.button("Run Ablation Study", key="ablation_run"):
            from models.ga_tuning import run_ga
            from utils.data_loader import get_genre_match
            from models.fuzzy import predict as fis_pred

            df         = st.session_state.df
            genre_cols = st.session_state.genre_cols

            # Build small training set
            sample = df.sample(min(80, len(df)), random_state=99)
            X_tr, y_tr = [], []
            for _, row in sample.iterrows():
                gm = get_genre_match(row, preferred_genres, genre_cols)
                try:
                    s = fis_pred(row["avg_rating"], row["popularity"], gm)
                    X_tr.append([row["avg_rating"], row["popularity"], gm])
                    y_tr.append(s)
                except Exception:
                    continue
            X_tr = np.array(X_tr)
            y_tr = np.array(y_tr)

            configs = [
                {"pop_size": 5,   "n_gen": 20, "label": "Pop=5, Gen=20"},
                {"pop_size": 10,  "n_gen": 20, "label": "Pop=10, Gen=20"},
                {"pop_size": 20,  "n_gen": 20, "label": "Pop=20, Gen=20"},
                {"pop_size": 20,  "n_gen": 50, "label": "Pop=20, Gen=50"},
                {"pop_size": 50,  "n_gen": 20, "label": "Pop=50, Gen=20"},
                {"pop_size": 50,  "n_gen": 50, "label": "Pop=50, Gen=50"},
            ]

            import plotly.graph_objects as go
            from utils.visualize import PALETTE

            colors = ["#4C9BE8", "#A78BFA", "#F4845F", "#6AC48A", "#F4C96A", "#F472B6"]
            fig_abl = go.Figure()
            summary_rows = []

            prog = st.progress(0)
            for k, cfg in enumerate(configs):
                prog.progress(int((k + 1) / len(configs) * 100), f"Running {cfg['label']}...")
                _, best_fit, history = run_ga(
                    X_tr, y_tr,
                    pop_size=cfg["pop_size"], n_generations=cfg["n_gen"],
                    crossover_rate=0.8, mutation_rate=0.1
                )
                gens  = [h[0] for h in history]
                bests = [-h[1] for h in history]

                fig_abl.add_trace(go.Scatter(
                    x=gens, y=bests, mode="lines",
                    name=cfg["label"], line=dict(color=colors[k], width=2)
                ))

                # Detect premature convergence 
                tail = bests[int(len(bests) * 0.7):]
                converged_early = (max(tail) - min(tail)) < 0.5 if tail else False
                summary_rows.append({
                    "Config": cfg["label"],
                    "Final MSE": f"{-best_fit:.2f}",
                    "Early Convergence": "Yes" if converged_early else "No"
                })

            prog.progress(100, "Done")

            fig_abl.update_layout(
                title="Ablation Study — GA Convergence per Config",
                xaxis_title="Generation", yaxis_title="MSE",
                paper_bgcolor="#0F1117", plot_bgcolor="#1A1D27",
                font=dict(color="#E8EAF0"), height=450,
                legend=dict(bgcolor="#1A1D27")
            )
            st.plotly_chart(fig_abl, width="stretch")

            st.markdown("#### Summary")
            st.dataframe(pd.DataFrame(summary_rows), width="stretch")

            st.markdown("""
            **Interpretasi:**
            - **Pop kecil (5-10):** konvergensi cepat tapi sering terjebak local optimum
            - **Pop besar (50+):** eksplorasi lebih luas, konvergensi lebih lambat
            - **Gen sedikit (20):** mungkin belum konvergen untuk pop besar
            - **Konvergensi prematur:** terjadi saat diversitas populasi menurun terlalu cepat
              (fitness plateau di generasi awal)
            """)
