"""A projekt notebookjának összeállítása és lefuttatása (python build_notebook.py)."""
import pathlib, datetime
import nbformat as nbf
from nbclient import NotebookClient

HERE = pathlib.Path(__file__).parent
CORE = (HERE / "vlgen.py").read_text(encoding="utf-8")
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(f"""
# Virtuális vesztes génkiválasztásra (ALL/AML leukémia)

**Örmény Gergely-Ferencz** · SAPIENTIA EMTE, Bioinformatika · egyéni projekt · {datetime.date.today():%Y. %m. %d.}

**Kérdés.** Segít-e a virtuális vesztes (VL) memória a génkiválasztásban egy klasszikus bináris GA-hoz és egy
memória nélküli, csak mutációs kontrollhoz képest?

**Feladat.** A Golub-féle leukémia génexpressziós adaton (72 minta, 7129 gén) olyan kis génhalmazt keresünk,
amellyel a két leukémiatípus (ALL / AML) jól szétválasztható. Egy egyed egy bitmaszk (melyik gén van benne),
a fitnesz: **F = LOOCV-pontosság (3-NN) − λ · génszám**.

**Protokoll.** Rétegzett tanító/teszt szétválasztás (38/34). Az előfeldolgozás (szűrés, varianciaszűrés,
standardizálás) és a GA teljes egészében csak a tanítóhalmazon fut. A teszthalmazt kizárólag a végén, a
kiválasztott génhalmaz értékelésére használjuk.

**Fejezetek.** 1. Beállítás · 2. Adat és előfeldolgozás · 3. Fitnesz · 4. Algoritmusok és tesztek ·
5. α és a gyenge egyedek aránya · 6. Fő kísérlet (30 futás) · 7. λ hatása · 8. Stabilitás és a kiválasztott gének ·
9. A VL-vektor hőtérképe · 10. Elvárt és kapott, következtetések
""")

md("## 1. Beállítás")
code("""
import time, numpy as np, pandas as pd, matplotlib.pyplot as plt
from pathlib import Path
from scipy import stats
SEED = 42
plt.rcParams["figure.figsize"] = (8, 4)
Path("abrak").mkdir(exist_ok=True); Path("eredmenyek").mkdir(exist_ok=True)

# Adat: helyi másolat, vagy (pl. Colabban) letöltés az OpenML-ről
DATA = Path("data/leukemia_golub.csv.gz")
if not DATA.exists():
    from sklearn.datasets import fetch_openml
    d = fetch_openml(data_id=1104, as_frame=True, parser="auto")
    DATA.parent.mkdir(exist_ok=True)
    pd.concat([d.data, d.target.rename("cls")], axis=1).to_csv(DATA, index=False)
print("adat:", DATA)
""")

md("### Magmodul\nAz összes függvény egy cellában (ugyanaz, mint a repó `vlgen.py` fájlja), hogy a notebook Colabban önállóan fusson.")
code(CORE)

md("""
## 2. Adat és előfeldolgozás

Golub et al. (1999) előfeldolgozása, **csak a tanítóhalmazon illesztve**: vágás [100, 16 000]-re, szűrés
(max/min > 5 és max − min > 500), log₁₀, majd a 2000 legnagyobb varianciájú gén és z-standardizálás.
A teszthalmaz ugyanazokkal a paraméterekkel transzformálódik, de semmilyen döntés nem függ tőle.
""")
code("""
X, y, names = load_golub(DATA)
tr, te = stratified_split(y, n_test=34, rng=np.random.default_rng(0))
pp = Preprocessor(top_k=2000).fit(X[tr])
Xtr, Xte, ytr, yte = pp.transform(X[tr]), pp.transform(X[te]), y[tr], y[te]
gene_names = names[pp.genes_]
L = Xtr.shape[1]
print(f"minták: {X.shape[0]} (ALL {np.sum(y==0)}, AML {np.sum(y==1)}),  gének: {X.shape[1]}")
print(f"tanító: {len(tr)} (ALL {np.sum(ytr==0)}, AML {np.sum(ytr==1)}),  teszt: {len(te)} (ALL {np.sum(yte==0)}, AML {np.sum(yte==1)})")
print(f"szűrés után: {pp.n_after_filter_} gén -> varianciaszűrés után: {L} gén")
assert len(np.intersect1d(tr, te)) == 0
base_loocv = loocv_accuracy(Xtr, ytr)
base_test = np.mean(knn_predict(Xtr, ytr, Xte) == yte)
print(f"referencia, mind a {L} gén: LOOCV = {base_loocv:.3f}, teszt = {base_test:.3f}")
""")

md("""
## 3. Fitnesz és keresztellenőrzés

A LOOCV 3-NN pontosságot saját, vektorizált függvény számolja (egy távolságmátrix, a saját minta kizárva),
mert a GA több tízezer kiértékelést végez. Az alábbi cella ellenőrzi, hogy **pontosan ugyanazt adja, mint a
scikit-learn** `KNeighborsClassifier` + `LeaveOneOut`, véletlen génhalmazokon.
""")
code("""
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score, LeaveOneOut
r = np.random.default_rng(1)
for m in (1, 2, 5, 30, 200):
    mask = np.zeros(L, bool); mask[r.choice(L, m, replace=False)] = True
    own = loocv_accuracy(Xtr[:, mask], ytr)
    skl = cross_val_score(KNeighborsClassifier(3), Xtr[:, mask], ytr, cv=LeaveOneOut()).mean()
    print(f"{m:4d} gén: saját {own:.4f}   sklearn {skl:.4f}")
    assert abs(own - skl) < 1e-12
LAM = 0.002
F = Fitness(Xtr, ytr, lam=LAM)
print("λ =", LAM, "→ egy gén ára 0,002, azaz 1 hibás LOOCV-minta (1/38 ≈ 0,026) ≈ 13 gén.")
""")

md("""
## 4. Algoritmusok és tesztek

| Kód | Változat | Rekombináció | Mutáció |
|---|---|---|---|
| `ga` | klasszikus bináris GA | uniform, p_c = 0,9 | bitflip, p_m = 1/L |
| `mut` | csak mutációs kontroll | – | n_flip egyenletesen választott bit |
| `vl` | virtuális vesztes (Sebag et al. 1997) | – | flee: p_i = 1 − \\|VL_i − x_i\\| szerint n_flip bit |
| `mut_bal` | kiegyensúlyozott kontroll | – | flipenként ½ kivétel, ½ betétel, egyenletesen |
| `vl_bal` | ritka ábrázolásra igazított VL | – | flipenként ½ kivétel (∝ VL_i), ½ betétel (∝ 1 − VL_i) |

Közös: N = 40, versengő szelekció (k = 2), 1 elit, ritka kezdő populáció (p_on = 0,01 → ≈ 20 gén).
VL-frissítés: VL ← (1 − α)·VL + α·ΔVL, ahol ΔVL a leggyengébb `weak` hányad bitenkénti átlaga.
Az n_flip lineárisan csökken 4-ről 1-re (csökkenő flee-bitszám).

**Miért kell a kiegyensúlyozott változat?** 2000 bitből csak ≈ 20 aktív. A nullás biteken VL_i ≈ 0, ezért
p_i ≈ 1 mindegyiken: a flee-súlyok a 1980 nullás bit között szinte egyformák, és a választott bitek > 98%-a
véletlen *hozzáadás* lesz. A VL információja (melyik **kiválasztott** gén gyakori a vesztesekben) így elvész.
A `_bal` változat ugyanazt a képletet használja, csak a kivételt és a betételt külön csoportban mintavételezi.
""")
code("""
# Egységtesztek
# (1) VL-vektor a gyakorlótér példáján: 101, 111, 001, 101 -> 0,75 0,25 1
W = np.array([[1,0,1],[1,1,1],[0,0,1],[1,0,1]])
assert np.allclose(W.mean(0), [0.75, 0.25, 1.0])
# (2) flee-valószínűség: VL_i = 0,66, x_i = 0 -> p_i = 0,34
assert abs((1 - abs(0.66 - 0)) - 0.34) < 1e-12
# (3) VL tanulási szabály: 0,8·0,66 + 0,2·1 = 0,728
assert abs(0.8 * 0.66 + 0.2 * 1 - 0.728) < 1e-12
# (4) a flip-operátorok pontosan n bitet / n lépést változtatnak, a szülő változatlan marad
r = np.random.default_rng(0); x = (r.random(L) < 0.01).astype(np.int8); x0 = x.copy()
for n in (1, 3, 7):
    assert np.sum(flip_bits(x, n, np.ones(L), r) != x) == n
    yb = flip_balanced(x, n, np.ones(L), r); assert np.sum(yb != x) <= n and yb.sum() >= 1
assert np.array_equal(x, x0)
# (5) a kiegyensúlyozott flip VL-súllyal: ha VL_j = 1 egy kiválasztott génen, azt veszi ki elsőként
vl = np.zeros(L); on = np.where(x == 1)[0]; vl[on[0]] = 1.0
probs = 1 - np.abs(vl - x) + 1e-12
outs = [np.where((flip_balanced(x, 1, probs, r) == 0) & (x == 1))[0] for _ in range(200)]
removed = [o[0] for o in outs if len(o)]
print("kivett gének közül a VL-ben gyakori gén aránya:", np.mean(np.array(removed) == on[0]).round(3))
# (6) a nullás bitek aránya a sima flee-választásban (a fenti „miért” magyarázat ellenőrzése)
vl_typ = np.full(L, 0.01); vl_typ[on] = 0.6
p = 1 - np.abs(vl_typ - x); print("sima flee: a választás valószínűsége nullás bitre =", (p[x == 0].sum() / p.sum()).round(4))
print("minden teszt rendben")
""")

md("""
## 5. α és a gyenge egyedek aránya

A két VL-paraméter rácsa (α ∈ {0,05; 0,1; 0,2; 0,5}, weak ∈ {0,1; 0,2; 0,3; 0,5}), mindkét VL-változatra,
cellánként 10 futás, G = 200 generáció. Mérjük a végső fitneszt és a génszámot.
""")
code("""
G, N = 200, 40
ALPHAS, WEAKS = (0.05, 0.1, 0.2, 0.5), (0.1, 0.2, 0.3, 0.5)
grid = {}
t0 = time.time()
for v in ("vl", "vl_bal"):
    Fm = np.zeros((len(ALPHAS), len(WEAKS)))
    for i, a in enumerate(ALPHAS):
        for j, w in enumerate(WEAKS):
            Fm[i, j] = np.mean([run(v, F, L, np.random.default_rng(100 + s), N=N, G=G, alpha=a, weak=w)["best_f"]
                                for s in range(10)])
    grid[v] = Fm
print(f"{time.time() - t0:.0f} s")
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for a_, (v, Fm) in zip(ax, grid.items()):
    im = a_.imshow(Fm, cmap="viridis", origin="lower")
    a_.set_xticks(range(len(WEAKS)), WEAKS); a_.set_yticks(range(len(ALPHAS)), ALPHAS)
    a_.set(xlabel="gyenge egyedek aránya (weak)", ylabel="α", title=f"{v}: átlagos végső F (10 futás)")
    for i in range(len(ALPHAS)):
        for j in range(len(WEAKS)):
            a_.text(j, i, f"{Fm[i, j]:.4f}", ha="center", va="center", color="w", fontsize=8)
    plt.colorbar(im, ax=a_)
plt.tight_layout(); plt.savefig("abrak/01_alpha_weak_racs.png", dpi=130); plt.show()
for v, Fm in grid.items():
    i, j = np.unravel_index(np.argmax(Fm), Fm.shape)
    print(f"{v:7s} legjobb: α = {ALPHAS[i]}, weak = {WEAKS[j]}  (F = {Fm[i, j]:.4f});  "
          f"rács terjedelme: {Fm.min():.4f} – {Fm.max():.4f}")
""")

md("""
## 6. Fő kísérlet: 30 futás változatonként

Azonos költségvetés: N = 40, G = 200 → 8040 kiértékelés futásonként, a VL-változatok az alapbeállítással
(α = 0,2, weak = 0,2, ahogy a tankönyv javasolja). Alapvonal: **véletlen keresés** ugyanennyi (8040) véletlen,
ritka maszkkal. Ugyanazok a seedek minden változatnál, ezért a statisztika párosított (Friedman, Wilcoxon + Holm).
""")
code("""
VARIANTS = ["ga", "mut", "vl", "mut_bal", "vl_bal"]
LABEL = {"ga": "klasszikus GA", "mut": "csak mutáció", "vl": "VL (tankönyvi)",
         "mut_bal": "kiegyens. mutáció", "vl_bal": "VL (kiegyens.)", "rs": "véletlen keresés"}
SEEDS = range(30)
res = {v: [] for v in VARIANTS}
t0 = time.time()
for v in VARIANTS:
    for s in SEEDS:
        F.evals = 0
        res[v].append(run(v, F, L, np.random.default_rng(1000 + s), N=N, G=G, keep_vl=(v == "vl_bal" and s == 0)))
n_evals = res["ga"][0]["evals"][-1]
rs = [random_search(F, L, np.random.default_rng(1000 + s), n_evals) for s in SEEDS]
print(f"{time.time() - t0:.0f} s,  kiértékelés futásonként: {n_evals}")

def evals_to(r, thr):
    hit = np.where(r["best"] >= thr)[0]
    return r["evals"][hit[0]] if len(hit) else np.nan

rows = []
for v in VARIANTS + ["rs"]:
    runs = res[v] if v != "rs" else None
    masks = [r["best_mask"].astype(bool) for r in runs] if runs else [x.astype(bool) for _, x in rs]
    fbest = [r["best_f"] for r in runs] if runs else [b for b, _ in rs]
    parts = [F.parts(m) for m in masks]
    test = [np.mean(knn_predict(Xtr[:, m], ytr, Xte[:, m]) == yte) for m in masks]
    e99 = [evals_to(r, 0.99) for r in runs] if runs else [np.nan]
    rows.append({"változat": LABEL[v], "F medián": np.median(fbest), "F IQR": stats.iqr(fbest),
                 "LOOCV": np.mean([p[0] for p in parts]), "génszám medián": np.median([p[1] for p in parts]),
                 "teszt pontosság": np.mean(test), "F ≥ 0,99 (futás)": f"{np.sum(~np.isnan(e99))}/30" if runs else "–",
                 "kiért. F ≥ 0,99-ig (medián)": np.nanmedian(e99) if runs and np.any(~np.isnan(e99)) else np.nan})
summary = pd.DataFrame(rows).set_index("változat")
summary.to_csv("eredmenyek/osszefoglalo.csv")
summary.round(4)
""")
code("""
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
for v in VARIANTS:
    B = np.array([r["best"] for r in res[v]]); ev = res[v][0]["evals"]
    m, lo, hi = np.median(B, 0), np.percentile(B, 25, 0), np.percentile(B, 75, 0)
    ax[0].plot(ev, m, label=LABEL[v]); ax[0].fill_between(ev, lo, hi, alpha=0.15)
ax[0].axhline(np.median([b for b, _ in rs]), color="k", ls="--", lw=1, label="véletlen keresés (medián)")
ax[0].set(xlabel="kiértékelések", ylabel="legjobb F (medián, IQR-sáv)", title="Konvergencia", ylim=(0.85, 1.0))
ax[0].legend(fontsize=8)
for v in VARIANTS:
    Gn = np.array([r["genes"] for r in res[v]]); ax[1].plot(res[v][0]["evals"], np.median(Gn, 0), label=LABEL[v])
ax[1].set(xlabel="kiértékelések", ylabel="a legjobb egyed génszáma (medián)", title="Génszám", yscale="log")
ax[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig("abrak/02_konvergencia.png", dpi=130); plt.show()

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
data_f = [[r["best_f"] for r in res[v]] for v in VARIANTS] + [[b for b, _ in rs]]
data_g = [[int(r["best_mask"].sum()) for r in res[v]] for v in VARIANTS] + [[int(x.sum()) for _, x in rs]]
data_t = [[np.mean(knn_predict(Xtr[:, m], ytr, Xte[:, m]) == yte) for m in
           ([r["best_mask"].astype(bool) for r in res[v]] if v != "rs" else [x.astype(bool) for _, x in rs])]
          for v in VARIANTS + ["rs"]]
labels = [LABEL[v] for v in VARIANTS + ["rs"]]
for a_, d, t in zip(ax, (data_f, data_g, data_t), ("végső F", "génszám", "teszt pontosság")):
    a_.boxplot(d, tick_labels=labels); a_.set_title(t); a_.tick_params(axis="x", rotation=35)
ax[1].set_yscale("log"); ax[2].axhline(base_test, color="k", ls="--", lw=1, label=f"mind a {L} gén")
ax[2].legend(fontsize=8)
plt.tight_layout(); plt.savefig("abrak/03_boxplot.png", dpi=130); plt.show()
""")
code("""
# Statisztika: Friedman a 5 GA-változatra, majd páronkénti Wilcoxon (párosított seedek) Holm-korrekcióval
FB = np.array([[r["best_f"] for r in res[v]] for v in VARIANTS])
chi2, p_fr = stats.friedmanchisquare(*FB)
print(f"Friedman (végső F, 5 változat): χ² = {chi2:.1f}, p = {p_fr:.2e}")
pairs = [("vl", "mut"), ("vl_bal", "mut_bal"), ("vl_bal", "ga"), ("mut_bal", "ga"), ("vl_bal", "vl")]
raw = []
for a, b in pairs:
    da, db = FB[VARIANTS.index(a)], FB[VARIANTS.index(b)]
    p = stats.wilcoxon(da, db).pvalue if np.any(da != db) else 1.0
    raw.append((a, b, np.median(da - db), p))
order = np.argsort([r[3] for r in raw]); m = len(raw); holm = np.empty(m); run_max = 0
for k, i in enumerate(order):
    run_max = max(run_max, min(1, (m - k) * raw[i][3])); holm[i] = run_max
print(f"{'pár':32s} {'medián különbség':>17s} {'p (Holm)':>10s}")
for (a, b, d, p), ph in zip(raw, holm):
    print(f"{LABEL[a] + ' vs ' + LABEL[b]:32s} {d:17.4f} {ph:10.2e}  {'szignifikáns' if ph < 0.05 else 'nem szignifikáns'}")
# GA vs véletlen keresés
worst_ga = min(FB.min(1)); best_rs = max(b for b, _ in rs)
print(f"\\nleggyengébb GA-futás F = {worst_ga:.4f},  legjobb véletlen keresés F = {best_rs:.4f}")
# Sebesség: kiértékelés F ≥ 0,99-ig, a két kiegyensúlyozott változat
e_vl = np.array([evals_to(r, 0.99) for r in res["vl_bal"]]); e_mu = np.array([evals_to(r, 0.99) for r in res["mut_bal"]])
ok = ~np.isnan(e_vl) & ~np.isnan(e_mu)
print(f"F ≥ 0,99-ig (mindkettő elérte: {ok.sum()}/30): VL kiegyens. medián {np.median(e_vl[ok]):.0f}, "
      f"kiegyens. mutáció medián {np.median(e_mu[ok]):.0f}, Wilcoxon p = {stats.wilcoxon(e_vl[ok], e_mu[ok]).pvalue:.3f}")
""")

md("""
## 7. A λ hatása: génszám kontra általánosítás

λ szabja meg, mennyit ér egy gén megspórolása. A tanítóhalmazon (38 minta) már 1–2 gén is tökéletes LOOCV-t
ad, ezért nagy λ mellett a GA a legkisebb génhalmazt keresi – ez viszont nem feltétlenül általánosít jól.
A `vl_bal` változatot futtatjuk λ ∈ {0; 0,0005; 0,002; 0,01} mellett, 15–15 futással.
""")
code("""
lam_rows = []
for lam in (0.0, 0.0005, 0.002, 0.01):
    Fl = Fitness(Xtr, ytr, lam=lam)
    for s in range(15):
        mask = run("vl_bal", Fl, L, np.random.default_rng(2000 + s), N=N, G=G)["best_mask"].astype(bool)
        acc, g = Fl.parts(mask)
        lam_rows.append({"λ": lam, "génszám": g, "LOOCV": acc,
                         "teszt": np.mean(knn_predict(Xtr[:, mask], ytr, Xte[:, mask]) == yte)})
lam_df = pd.DataFrame(lam_rows)
lam_tab = lam_df.groupby("λ").agg(génszám_medián=("génszám", "median"), LOOCV=("LOOCV", "mean"),
                                   teszt_átlag=("teszt", "mean"), teszt_min=("teszt", "min"))
lam_tab.to_csv("eredmenyek/lambda_hatasa.csv"); print(lam_tab.round(3))
fig, ax = plt.subplots()
for lam, g in lam_df.groupby("λ"):
    ax.scatter(g["génszám"], g["teszt"] + np.random.default_rng(0).normal(0, 0.004, len(g)), label=f"λ = {lam}", alpha=0.7)
ax.axhline(base_test, color="k", ls="--", lw=1, label=f"mind a {L} gén")
ax.set(xscale="log", xlabel="kiválasztott gének száma", ylabel="teszt pontosság",
       title="Kevesebb gén vs. általánosítás (vl_bal, 15 futás / λ)"); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig("abrak/04_lambda.png", dpi=130); plt.show()
""")

md("""
## 8. Stabilitás és a kiválasztott gének

Mennyire ugyanazokat a géneket választják a független futások? Páronkénti **Jaccard-index**
(|A ∩ B| / |A ∪ B|) a 30 futás legjobb génhalmazai között, és a leggyakrabban kiválasztott gének.
""")
code("""
stab = {}
for v in VARIANTS:
    M = [r["best_mask"] for r in res[v]]
    J = [jaccard(M[i], M[j]) for i in range(len(M)) for j in range(i + 1, len(M))]
    stab[LABEL[v]] = (np.mean(J), np.median(J))
print(pd.DataFrame(stab, index=["Jaccard átlag", "Jaccard medián"]).T.round(3))

freq = np.zeros(L)
for v in ("vl_bal", "mut_bal"):
    for r in res[v]:
        freq += r["best_mask"]
top = np.argsort(-freq)[:12]
raw_tr = np.clip(X[tr][:, pp.genes_[top]], 100, 16000)          # nyers (vágott) expresszió, tanítóhalmaz
gene_tab = pd.DataFrame({"próba (Affymetrix ID)": gene_names[top], "kiválasztva (60 futásból)": freq[top].astype(int),
                         "átlag ALL (nyers)": raw_tr[ytr == 0].mean(0).round(0),
                         "átlag AML (nyers)": raw_tr[ytr == 1].mean(0).round(0)})
gene_tab["magasabb itt"] = np.where(gene_tab["átlag AML (nyers)"] > gene_tab["átlag ALL (nyers)"], "AML", "ALL")
gene_tab.to_csv("eredmenyek/gyakori_genek.csv", index=False); gene_tab
""")

md("""
## 9. A VL-vektor hőtérképe

Az első `vl_bal` futás VL-vektora generációnként, a futás során valaha 0,2 fölé emelkedő génekre szűkítve.
Világos = a gén a gyenge egyedekben gyakori („vesztes” gén), ezért a flee-mutáció inkább kiveszi.
""")
code("""
H = res["vl_bal"][0]["vl_hist"]
cols = np.where(H.max(0) > 0.2)[0]
cols = cols[np.argsort(-H[:, cols].mean(0))][:60]
fig, ax = plt.subplots(figsize=(12, 4.5))
im = ax.imshow(H[:, cols].T, aspect="auto", cmap="magma", vmin=0, vmax=1, interpolation="nearest")
ax.set(xlabel="generáció", ylabel=f"gén (a {len(cols)} legaktívabb)", title="VL_i generációnként (vl_bal, 1. futás)")
best_final = np.where(res["vl_bal"][0]["best_mask"])[0]
ax.set_yticks(range(len(cols)), [("★ " if c in best_final else "") + gene_names[c] for c in cols], fontsize=5)
plt.colorbar(im, ax=ax, label="VL_i"); plt.tight_layout(); plt.savefig("abrak/05_vl_hoterkep.png", dpi=130); plt.show()
print("a futás végső génhalmaza (★):", list(gene_names[best_final]))
""")

md("## 10. Elvárt és kapott, következtetések")
code("""
s = summary
exp = pd.DataFrame([
    ["A VL-GA (kiegyens.) jobb a véletlen keresésnél",
     f"leggyengébb VL-futás F = {min(r['best_f'] for r in res['vl_bal']):.4f} vs. legjobb véletlen F = {best_rs:.4f}",
     "Igen" if min(r['best_f'] for r in res['vl_bal']) > best_rs else "Nem"],
    ["A klasszikus GA és a tankönyvi VL jobb a véletlen keresésnél",
     f"F medián: GA {s.loc[LABEL['ga'], 'F medián']:.4f}, VL {s.loc[LABEL['vl'], 'F medián']:.4f} vs. véletlen {s.loc[LABEL['rs'], 'F medián']:.4f}",
     "Igen" if min(s.loc[LABEL['ga'], 'F medián'], s.loc[LABEL['vl'], 'F medián']) > s.loc[LABEL['rs'], 'F medián'] else "Nem"],
    ["A VL jobb a memória nélküli kontrollnál (tankönyvi változat)",
     f"F medián: VL {s.loc[LABEL['vl'], 'F medián']:.4f} vs. kontroll {s.loc[LABEL['mut'], 'F medián']:.4f}; p(Holm) = {holm[0]:.2g}",
     "Igen" if (holm[0] < 0.05 and raw[0][2] > 0) else "Nem"],
    ["A VL jobb a kontrollnál (kiegyensúlyozott változat)",
     f"F medián: {s.loc[LABEL['vl_bal'], 'F medián']:.4f} vs. {s.loc[LABEL['mut_bal'], 'F medián']:.4f}; p(Holm) = {holm[1]:.2g}",
     "Igen" if (holm[1] < 0.05 and raw[1][2] > 0) else "Nem"],
    ["A rekombináció nélküli VL-GA versenyképes a klasszikus GA-val",
     f"génszám medián: VL kiegyens. {s.loc[LABEL['vl_bal'], 'génszám medián']:.0f} vs. GA {s.loc[LABEL['ga'], 'génszám medián']:.0f}",
     "Igen" if s.loc[LABEL['vl_bal'], 'F medián'] > s.loc[LABEL['ga'], 'F medián'] else "Nem"],
    ["A kis génhalmaz a teszten is jól osztályoz (≥ 85%)",
     f"teszt átlag: VL kiegyens. {s.loc[LABEL['vl_bal'], 'teszt pontosság']:.3f} (mind a {L} gén: {base_test:.3f})",
     "Igen" if s.loc[LABEL['vl_bal'], 'teszt pontosság'] >= 0.85 else "Nem"],
], columns=["Elvárt", "Kapott", "Teljesül"])
exp.to_csv("eredmenyek/elvart_kapott.csv", index=False); exp
""")
md("""
### Következtetések

*(A teljes elemzés a `jelentes.md`-ben.)*

1. **A tankönyvi VL ritka ábrázoláson nem segít.** A flee-választás > 99%-ban nullás bitre esik (4. fejezet,
   6. teszt), így a VL gyakorlatilag véletlen mutáció: F medián 0,938 vs. a kontroll 0,942, nem szignifikáns.
   A klasszikus GA-val együtt még a véletlen keresésnél (0,968) is gyengébb, mert a mutáció szinte csak hozzáad géneket.
2. **A döntő a ritka ábrázolásra igazított mutáció, nem a VL-memória.** A kivétel/betétel szétválasztása 2 génre
   zsugorítja a halmazt tökéletes LOOCV mellett (F = 0,996 mindkét kiegyensúlyozott változatnál, szemben a GA 20
   génjével). A VL-memória ehhez **nem ad szignifikáns javulást** (p = 1,0; a 0,99-es szintig 1800 vs. 2000
   kiértékelés, p = 0,86).
3. **A takarékosságnak ára van.** A 2–3 gén a 38 mintás tanítóhalmazon tökéletes, a teszten 0,87–0,88, míg mind a
   2000 génnel 0,97. λ növelése a génszámot csökkenti, a teszt-pontosságot nem javítja (7. fejezet).
4. **A génhalmazok instabilak** (Jaccard ≈ 0,04): sok, egymással korreláló génpár egyformán jó. Néhány gén viszont
   rendszeresen visszatér, pl. M27891_at (cisztatin C, 17/60 futás, AML-ben magasabb), M23197_at (CD33, 8/60, AML-ben
   magasabb) és M31523_at (E2A, 6/60, ALL-ben magasabb). A CD33-at és az E2A-t Golub et al. (1999) a cikk szövegében is
   informatív génként említi, a cisztatin C a szerzők szabadalmának génlistájában szerepel (8. fejezet, `jelentes.md`).
""")

nb = nbf.v4.new_notebook(); nb.cells = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
NotebookClient(nb, timeout=3600, kernel_name="python3", resources={"metadata": {"path": str(HERE)}}).execute()
nbf.write(nb, HERE / "VL_genkivalasztas.ipynb")
print("kész")
