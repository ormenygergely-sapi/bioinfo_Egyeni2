"""Virtuális vesztes (VL) génkiválasztásra – magmodul.

Adat: Golub et al. (1999) leukémia (ALL/AML), 72 minta × 7129 gén (OpenML 1104).
Minden lépés, ami adatból „tanul” (szűrés, standardizálás), CSAK a tanítóhalmazon
illeszkedik; a teszthalmazt csak a legvégén, a kiválasztott génhalmaz értékelésére használjuk.
"""
import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------- adat
def load_golub(path="data/leukemia_golub.csv.gz"):
    df = pd.read_csv(path)
    y = (df.pop("cls").to_numpy() == "AML").astype(int)      # 0 = ALL, 1 = AML
    return df.to_numpy(float), y, np.array(df.columns)


def stratified_split(y, n_test, rng):
    """Rétegzett tanító/teszt szétválasztás (az osztályarány mindkét részben megmarad)."""
    test = []
    for c in np.unique(y):
        idx = rng.permutation(np.where(y == c)[0])
        k = int(round(n_test * np.mean(y == c)))
        test.extend(idx[:k])
    test = np.sort(np.array(test))
    train = np.setdiff1d(np.arange(len(y)), test)
    return train, test


class Preprocessor:
    """Golub-féle előfeldolgozás, csak a tanítóhalmazon illesztve:
    1) vágás [100, 16000]-re, 2) log10, 3) szűrés: max/min > 5 és max − min > 500
    (nyers skálán), 4) a top_k legnagyobb varianciájú gén, 5) z-standardizálás."""

    def __init__(self, top_k=2000, floor=100, ceil=16000):
        self.top_k, self.floor, self.ceil = top_k, floor, ceil

    def fit(self, X):
        Xc = np.clip(X, self.floor, self.ceil)
        mx, mn = Xc.max(0), Xc.min(0)
        keep = np.where((mx / mn > 5) & (mx - mn > 500))[0]
        L = np.log10(Xc[:, keep])
        order = np.argsort(-L.var(0), kind="stable")[: self.top_k]
        self.genes_ = keep[order]
        L = L[:, order]
        self.mu_, self.sd_ = L.mean(0), L.std(0) + 1e-12
        self.n_after_filter_ = len(keep)
        return self

    def transform(self, X):
        L = np.log10(np.clip(X[:, self.genes_], self.floor, self.ceil))
        return (L - self.mu_) / self.sd_


# ----------------------------------------------------------------------------- osztályozó
def knn_predict(Xtr, ytr, Xte, k=3):
    """k-NN (euklideszi) – egyszerű, paraméterszegény osztályozó."""
    d = ((Xte[:, None, :] - Xtr[None, :, :]) ** 2).sum(-1)
    nn = np.argsort(d, axis=1, kind="stable")[:, :k]
    return (ytr[nn].mean(1) > 0.5).astype(int)


def loocv_accuracy(Xs, y, k=3):
    """Leave-one-out k-NN pontosság a kiválasztott géneken (Xs: n × m).
    A páronkénti távolságmátrix egyszer számolódik, a saját minta kizárva."""
    if Xs.shape[1] == 0:
        return 0.0
    sq = (Xs ** 2).sum(1)
    D = sq[:, None] + sq[None, :] - 2 * Xs @ Xs.T
    np.fill_diagonal(D, np.inf)
    nn = np.argsort(D, axis=1, kind="stable")[:, :k]
    pred = (y[nn].mean(1) > 0.5).astype(int)
    return float(np.mean(pred == y))


class Fitness:
    """F(maszk) = LOOCV-pontosság − λ · (kiválasztott gének száma). Kiértékelés-számlálóval."""

    def __init__(self, Xtr, ytr, lam=0.002, k=3):
        self.X, self.y, self.lam, self.k = Xtr, ytr, lam, k
        self.evals = 0
        self.cache = {}

    def __call__(self, mask):
        self.evals += 1
        key = np.packbits(mask).tobytes()
        if key not in self.cache:
            acc = loocv_accuracy(self.X[:, mask.astype(bool)], self.y, self.k)
            self.cache[key] = (acc, int(mask.sum()))
        acc, m = self.cache[key]
        return acc - self.lam * m

    def parts(self, mask):
        acc = loocv_accuracy(self.X[:, mask.astype(bool)], self.y, self.k)
        return acc, int(mask.sum())


# ----------------------------------------------------------------------------- GA közös részek
def init_population(N, L, p_on, rng):
    """Ritka kezdő populáció: minden gén p_on valószínűséggel kerül be (≈ p_on·L gén)."""
    P = (rng.random((N, L)) < p_on).astype(np.int8)
    P[P.sum(1) == 0, rng.integers(L)] = 1
    return P


def tournament(fit, n, rng, k=2):
    cand = rng.integers(0, len(fit), size=(n, k))
    return cand[np.arange(n), np.argmax(fit[cand], axis=1)]


def flip_bits(x, n_flip, probs, rng):
    """n_flip különböző bit átfordítása; a választás valószínűsége ∝ probs."""
    y = x.copy()
    p = probs / probs.sum()
    idx = rng.choice(len(x), size=n_flip, replace=False, p=p)
    y[idx] = 1 - y[idx]
    return y


def flip_balanced(x, n_flip, probs, rng):
    """Ritka ábrázoláshoz igazított flip: minden flipnél 1/2 eséllyel egy kiválasztott gént
    veszünk ki, 1/2 eséllyel egy ki nem választottat teszünk be; a csoporton belül a
    választás ∝ probs. (VL-nél: kivétel ∝ VL_i, betétel ∝ 1 − VL_i.)"""
    y = x.copy()
    for _ in range(n_flip):
        grp = np.where(y == 1)[0] if (rng.random() < 0.5 and y.sum() > 1) else np.where(y == 0)[0]
        p = probs[grp] / probs[grp].sum()
        j = grp[rng.choice(len(grp), p=p)]
        y[j] = 1 - y[j]
    return y


def n_flip_schedule(g, G, m_start, m_end):
    """Lineárisan csökkenő mutációs bitszám (VL: „csökkenő számú bitre alkalmazott flee”)."""
    return int(round(m_start + (m_end - m_start) * g / max(G - 1, 1)))


# ----------------------------------------------------------------------------- algoritmusok
def run(variant, fitness, L, rng, N=40, G=150, p_on=0.01, pc=0.9,
        alpha=0.2, weak=0.2, m_start=4, m_end=1, keep_vl=False):
    """Egy futás.

    variant:
      "ga"      – klasszikus bináris GA: versengő szelekció, uniform keresztezés (pc),
                  bitflip mutáció (pm = 1/L, plusz legalább egy bit), 1 elit.
      "mut"     – rekombináció nélküli GA, n_flip egyenletesen választott bit átfordítása
                  (a VL-GA kontrollja: minden ugyanaz, csak a VL-memória hiányzik).
      "vl"      – virtuális vesztes GA (Sebag et al. 1997): rekombináció nélkül,
                  flee-mutáció: p_i = 1 − |VL_i − x_i|, VL ← (1 − α)·VL + α·ΔVL,
                  ahol ΔVL a populáció leggyengébb `weak` hányadának bitenkénti átlaga.
      "mut_bal" – mint "mut", de a flipek fele kivesz, fele betesz egy gént (flip_balanced).
      "vl_bal"  – mint "vl", de kiegyensúlyozott flippel: a ritka ábrázoláshoz igazított VL.
    """
    P = init_population(N, L, p_on, rng)
    f = np.array([fitness(x) for x in P])
    VL = P[np.argsort(f)[: max(1, int(weak * N))]].mean(0)       # kezdeti VL
    hist = {"best": [], "mean": [], "genes": [], "evals": [], "div": []}
    vl_hist = []

    def log():
        b = np.argmax(f)
        hist["best"].append(f[b]); hist["mean"].append(f.mean())
        hist["genes"].append(int(P[b].sum())); hist["evals"].append(fitness.evals)
        hist["div"].append(float(P.std(0).mean()))
        if keep_vl:
            vl_hist.append(VL.copy())

    log()
    for g in range(G):
        elite = P[np.argmax(f)].copy()
        par = tournament(f, N, rng)
        n_flip = n_flip_schedule(g, G, m_start, m_end)
        if variant == "ga":
            kids = P[par].copy()
            for i in range(0, N - 1, 2):
                if rng.random() < pc:
                    swap = rng.random(L) < 0.5
                    a, b = kids[i].copy(), kids[i + 1].copy()
                    kids[i][swap], kids[i + 1][swap] = b[swap], a[swap]
            mask = rng.random(kids.shape) < 1.0 / L
            kids[mask] = 1 - kids[mask]
            for i in np.where(~mask.any(1))[0]:              # legalább egy bit változzon
                j = rng.integers(L); kids[i, j] = 1 - kids[i, j]
        else:
            kids = np.empty_like(P)
            for i in range(N):
                x = P[par[i]]
                probs = (1.0 - np.abs(VL - x) + 1e-6) if variant.startswith("vl") else np.ones(L)
                if variant.endswith("_bal"):
                    kids[i] = flip_balanced(x, n_flip, probs, rng)
                else:
                    kids[i] = flip_bits(x, n_flip, probs, rng)
        kids[0] = elite                                       # elitizmus (mindhárom változatnál)
        P = kids
        f = np.array([fitness(x) for x in P])
        if variant.startswith("vl"):
            weak_idx = np.argsort(f, kind="stable")[: max(1, int(weak * N))]
            VL = (1 - alpha) * VL + alpha * P[weak_idx].mean(0)
        log()
    b = np.argmax(f)
    out = {k: np.array(v) for k, v in hist.items()}
    out["best_mask"] = P[b].copy()
    out["best_f"] = f[b]
    if keep_vl:
        out["vl_hist"] = np.array(vl_hist)
    return out


def random_search(fitness, L, rng, n_evals, p_on=0.01):
    """Alapvonal: ugyanannyi véletlen (ritka) maszk kiértékelése."""
    best, best_x = -np.inf, None
    for _ in range(n_evals):
        x = (rng.random(L) < p_on).astype(np.int8)
        v = fitness(x)
        if v > best:
            best, best_x = v, x
    return best, best_x


def jaccard(a, b):
    a, b = set(np.where(a)[0]), set(np.where(b)[0])
    return len(a & b) / max(len(a | b), 1)
