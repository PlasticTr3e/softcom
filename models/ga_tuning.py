import copy
import numpy as np
from models.fuzzy import DEFAULT_PARAMS, build_fis
from joblib import Parallel, delayed

# Input variable MF bounds
BOUNDS = {
    "avg_rating": {
        "low":    [(1, 1), (1, 1), (2, 5), (4, 7)],
        "medium": [(3, 6), (4, 7), (5, 8)],
        "high":   [(5, 8), (7, 9.5), (10, 10), (10, 10)],
    },
    "popularity": {
        "low":    [(0, 0), (0, 0), (0.1, 0.3), (0.2, 0.5)],
        "medium": [(0.1, 0.4), (0.3, 0.6), (0.5, 0.9)],
        "high":   [(0.4, 0.8), (0.6, 0.9), (1, 1), (1, 1)],
    },
    "genre_match": {
        "low":    [(0, 0), (0, 0), (0.1, 0.3), (0.2, 0.5)],
        "medium": [(0.1, 0.4), (0.3, 0.6), (0.5, 0.9)],
        "high":   [(0.4, 0.8), (0.6, 0.9), (1, 1), (1, 1)],
    },
}

# Map param positions (for encoding/decoding)
PARAM_MAP = []  # list of (var, term, idx_in_term)
for var in ["avg_rating", "popularity", "genre_match"]:
    for term, bounds_list in BOUNDS[var].items():
        for i, _ in enumerate(bounds_list):
            PARAM_MAP.append((var, term, i))

N_GENES = len(PARAM_MAP)


def encode(params):
    """Convert params dict → chromosome (1D numpy array)."""
    chrom = np.zeros(N_GENES)
    for g_idx, (var, term, i) in enumerate(PARAM_MAP):
        chrom[g_idx] = params[var][term][i]
    return chrom


def decode(chrom):
    """Convert chromosome → params dict (deep copy of DEFAULT_PARAMS base)."""
    params = copy.deepcopy(DEFAULT_PARAMS)
    for g_idx, (var, term, i) in enumerate(PARAM_MAP):
        params[var][term][i] = chrom[g_idx]
    
    for var in ["avg_rating", "popularity", "genre_match"]:
        for term, p in params[var].items():
            p.sort()
    return params


def random_chromosome():
    """Generate a random valid chromosome within bounds."""
    chrom = np.zeros(N_GENES)
    for g_idx, (var, term, i) in enumerate(PARAM_MAP):
        lo, hi = BOUNDS[var][term][i]
        chrom[g_idx] = np.random.uniform(lo, hi)
    return chrom

def fitness(chrom, X_train, y_train):
    """
    Evaluate chromosome on training data.
    Returns negative MSE (higher = better).
    """
    params = decode(chrom)
    
    try:
        # Build FIS SATU KALI saja untuk seluruh array data latih
        sim, _, _ = build_fis(params)
    except Exception:
        # Jika rekontruksi FIS karena ruleset rusak -> beri penalti besar tanpa dilooping
        return -1e6

    errors = []
    for (rating, pop, genre), target in zip(X_train, y_train):
        try:
            # Gunakan control system `sim` berulang kali
            sim.input["avg_rating"]   = float(np.clip(rating, 1, 10))
            sim.input["popularity"]   = float(np.clip(pop, 0, 1))
            sim.input["genre_match"]  = float(np.clip(genre, 0, 1))
            sim.compute()
            pred = sim.output["recommendation_score"]
            errors.append((pred - target) ** 2)
        except Exception:
            errors.append(1e6)
            
    mse = np.mean(errors)
    return -mse  # GA maximizes fitness


def selection(population, fitnesses, n_select):
    """Tournament selection."""
    selected = []
    for _ in range(n_select):
        i, j = np.random.choice(len(population), 2, replace=False)
        winner = i if fitnesses[i] > fitnesses[j] else j
        selected.append(population[winner].copy())
    return selected


def crossover(parent1, parent2, rate=0.8):
    """Single-point crossover."""
    if np.random.rand() > rate:
        return parent1.copy(), parent2.copy()
    pt = np.random.randint(1, N_GENES)
    c1 = np.concatenate([parent1[:pt], parent2[pt:]])
    c2 = np.concatenate([parent2[:pt], parent1[pt:]])
    return c1, c2


def mutate(chrom, rate=0.1):
    """Gaussian mutation within bounds."""
    chrom = chrom.copy()
    for g_idx, (var, term, i) in enumerate(PARAM_MAP):
        if np.random.rand() < rate:
            lo, hi = BOUNDS[var][term][i]
            noise = np.random.normal(0, (hi - lo) * 0.1)
            chrom[g_idx] = np.clip(chrom[g_idx] + noise, lo, hi)
    return chrom


def run_ga(
    X_train, y_train,
    pop_size=30,
    n_generations=50,
    crossover_rate=0.8,
    mutation_rate=0.1,
    progress_callback=None,
):
    """
    Run GA to optimize FIS MF parameters.

    Returns:
        best_params  : dict (best decoded params)
        best_fitness : float (best -MSE, higher is better)
        history      : list of (generation, best_fitness, mean_fitness)
    """

    # Initialize population
    population = [random_chromosome() for _ in range(pop_size)]
    history = []
    best_chrom = None
    best_fit   = -np.inf

    for gen in range(n_generations):
        fitnesses = Parallel(n_jobs=-1)(
            delayed(fitness)(c, X_train, y_train) for c in population
        )

        gen_best  = max(fitnesses)
        gen_mean  = np.mean(fitnesses)
        history.append((gen + 1, gen_best, gen_mean))

        # Track global best
        best_idx = int(np.argmax(fitnesses))
        if fitnesses[best_idx] > best_fit:
            best_fit   = fitnesses[best_idx]
            best_chrom = population[best_idx].copy()

        if progress_callback:
            progress_callback(gen + 1, n_generations, gen_best, gen_mean)

        # Next generation
        n_elite = max(1, pop_size // 10)
        elite_idx = np.argsort(fitnesses)[-n_elite:]
        elites = [population[i].copy() for i in elite_idx]

        selected  = selection(population, fitnesses, pop_size - n_elite)
        offspring = []
        for k in range(0, len(selected) - 1, 2):
            c1, c2 = crossover(selected[k], selected[k + 1], crossover_rate)
            offspring.append(mutate(c1, mutation_rate))
            offspring.append(mutate(c2, mutation_rate))
        if len(offspring) < pop_size - n_elite:
            offspring.append(mutate(selected[-1], mutation_rate))

        population = elites + offspring[:pop_size - n_elite]

    best_params = decode(best_chrom)
    return best_params, best_fit, history
