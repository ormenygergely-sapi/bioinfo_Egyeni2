# Virtuális vesztes génkiválasztásra (ALL/AML leukémia)

Örmény Gergely-Ferencz · SAPIENTIA EMTE, Bioinformatika · egyéni projekt

VL-alapú genetikus algoritmus génkiválasztásra a Golub-féle leukémia génexpressziós adaton (72 minta, 7129 gén). A VL-GA-t egy klasszikus bináris GA-val, memória nélküli kontrollokkal és véletlen kereséssel vetem össze. A fitnesz: LOOCV 3-NN pontosság − λ · génszám.

**Fő eredmény:**
- A tankönyvi VL flee-mutáció ritka (sok nullás bit) ábrázoláson nem jobb a véletlen mutációnál.
- Ha a mutáció külön kezeli a gének kivételét és betételét, a VL-GA 2 génnel éri el a tökéletes LOOCV-t, szemben a klasszikus GA 20 génjével.
- A VL-memória ehhez ezen az adaton nem ad szignifikáns többletet.

A részletek a [jelentes.md](jelentes.md)-ben vannak.

## Fájlok

| Fájl | Tartalom |
|---|---|
| `VL_genkivalasztas.ipynb` | a teljes, lefuttatott notebook (10 fejezet, ábrák, táblázatok) |
| `jelentes.md` | jelentés: protokoll, eredmények, elvárt–kapott, értelmezés |
| `vlgen.py` | magmodul (adat, előfeldolgozás, fitnesz, GA-változatok); a notebook egy cellában tartalmazza |
| `build_notebook.py` | a notebook összeállítása és futtatása |
| `data/leukemia_golub.csv.gz` | az adat (OpenML 1104) |
| `abrak/` | ábrák: α × weak rács, konvergencia, boxplot, λ hatása, VL-hőtérkép |
| `eredmenyek/` | CSV-k: összefoglaló, λ hatása, gyakori gének, elvárt–kapott |

## Futtatás

- **Windows:** `setup_and_run.bat`. Létrehozza a `.venv` környezetet, telepíti a `requirements.txt` csomagjait, és megnyitja a notebookot.
- **Colab:** töltsd fel a notebookot, majd „Az összes futtatása”. Ha a `data/` mappa hiányzik, a notebook letölti az adatot az OpenML-ről.

A teljes futás kb. 6 perc. Minden seed rögzített, ezért az eredmények reprodukálhatók.
