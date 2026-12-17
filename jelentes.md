# Virtuális vesztes génkiválasztásra – jelentés

**Örmény Gergely-Ferencz** · SAPIENTIA EMTE, Bioinformatika · egyéni projekt

## 1. Kérdés

Segít-e a virtuális vesztes (VL) memória a génkiválasztásban? A VL egy klasszikus bináris GA-val és egy memória nélküli, csak mutációs kontrollal szemben áll. A feladat egy kis génhalmaz keresése, amellyel a két leukémiatípus (ALL / AML) jól szétválasztható.

## 2. Adat és protokoll

- **Adat:** Golub et al. (1999), 72 csontvelőminta (47 ALL, 25 AML) × 7129 Affymetrix-próba (OpenML 1104).
- **Szétválasztás:** rétegzett, 38 tanító (25/13) és 34 teszt (22/12) minta, rögzített seeddel.
- **Előfeldolgozás csak a tanítóhalmazon:**
  - vágás [100, 16 000]-re;
  - szűrés max/min > 5 és max − min > 500 alapján (2860 gén marad);
  - log₁₀, majd a 2000 legnagyobb varianciájú gén;
  - z-standardizálás.

  A teszthalmaz ugyanezekkel a paraméterekkel transzformálódik, de semmilyen döntés nem függ tőle.
- **Fitnesz:** F = LOOCV-pontosság (3-NN) − λ · génszám, λ = 0,002. Egy hibás LOOCV-minta (1/38) kb. 13 gént ér.
- **Ellenőrzés:** a saját vektorizált LOOCV pontosan egyezik a scikit-learn `KNeighborsClassifier` + `LeaveOneOut` eredményével. Egységtesztek ellenőrzik a VL-vektort, a flee-valószínűséget, a tanulási szabályt és a flip-operátorokat (a gyakorlótér p12-es példáin).
- **Referencia:** mind a 2000 génnel a LOOCV 0,895, a teszt 0,971.

## 3. Algoritmusok

Közös beállítások: N = 40, G = 200 (8040 kiértékelés futásonként), versengő szelekció (k = 2), 1 elit, ritka kezdő populáció (kb. 20 gén).

| Változat | Leírás |
|---|---|
| klasszikus GA | uniform keresztezés (p_c = 0,9), bitflip p_m = 1/L |
| csak mutáció | rekombináció nélkül, n_flip egyenletesen választott bit (4 → 1, lineárisan csökken) |
| **VL (tankönyvi)** | Sebag et al. (1997): flee-mutáció p_i = 1 − \|VL_i − x_i\| szerint; VL ← (1 − α)VL + α·ΔVL, ΔVL a leggyengébb 20% átlaga, α = 0,2 |
| kiegyensúlyozott mutáció | flipenként ½ eséllyel egy kiválasztott gén kivétele, ½ eséllyel egy új gén betétele, egyenletesen |
| **VL (kiegyensúlyozott)** | ugyanaz a VL-képlet, de a kivétel ∝ VL_i, a betétel ∝ 1 − VL_i, külön csoportban mintavételezve |
| véletlen keresés | 8040 véletlen ritka maszk (alapvonal) |

**Miért kellett a kiegyensúlyozott változat?** 2000 bitből csak kb. 20 aktív. A nullás biteken VL_i ≈ 0, ezért p_i ≈ 1. Egy tipikus VL-vektornál a flee-választás **99,15%-ban nullás bitre esik**, vagyis véletlen gén-hozzáadás lesz belőle. Pontosan az a VL-információ vész el, hogy melyik *kiválasztott* gén gyakori a vesztesekben. A kiegyensúlyozott változat ezt a képlet megváltoztatása nélkül javítja.

## 4. Eredmények

### 4.1 α és a gyenge egyedek aránya (rács, 10 futás/cella)

| Változat | Legjobb beállítás | A rács terjedelme (átlagos F) |
|---|---|---|
| VL (tankönyvi) | α = 0,5, weak = 0,3 | 0,9405 – 0,9474 |
| VL (kiegyensúlyozott) | α = 0,2, weak = 0,1 | 0,9924 – 0,9956 |

Mindkét változat **érzéketlen** α-ra és a gyenge egyedek arányára. A különbségek a futások közötti szóráson belül vannak, ezért a fő kísérletben a tankönyvi α = 0,2, weak = 0,2 maradt.

### 4.2 Fő kísérlet (30 futás, párosított seedek)

| Változat | F medián (IQR) | génszám medián | LOOCV | teszt pontosság | F ≥ 0,99 |
|---|---|---|---|---|---|
| klasszikus GA | 0,960 (0,011) | 20 | 1,000 | 0,912 | 0/30 |
| csak mutáció | 0,942 (0,018) | 28,5 | 0,998 | 0,899 | 0/30 |
| VL (tankönyvi) | 0,938 (0,010) | 31 | 0,998 | 0,898 | 0/30 |
| kiegyensúlyozott mutáció | **0,996** (0,002) | **2** | 1,000 | 0,888 | 30/30 (medián 2000 kiért.) |
| VL (kiegyensúlyozott) | **0,996** (0,002) | **2** | 1,000 | 0,880 | 29/30 (medián 1800 kiért.) |
| véletlen keresés | 0,968 (0,008) | 16 | 1,000 | 0,907 | – |

**Statisztika:** Friedman-teszt az 5 GA-változatra: χ² = 106,7, p = 3,7·10⁻²². Páronkénti Wilcoxon-teszt Holm-korrekcióval:

- VL (tankönyvi) vs. csak mutáció: **nem szignifikáns** (p = 1,0);
- VL (kiegyens.) vs. kiegyens. mutáció: **nem szignifikáns** (p = 1,0; a 0,99-es szintig 1800 vs. 2000 kiértékelés, p = 0,86);
- VL (kiegyens.) vs. klasszikus GA: szignifikáns, p = 8·10⁻⁶;
- VL (kiegyens.) vs. VL (tankönyvi): szignifikáns, p = 8·10⁻⁶.

### 4.3 λ hatása (VL kiegyens., 15 futás/λ)

| λ | génszám medián | LOOCV | teszt átlag | teszt min. |
|---|---|---|---|---|
| 0 | 20 | 1,000 | 0,867 | 0,647 |
| 0,0005 | 3 | 1,000 | 0,867 | 0,794 |
| 0,002 | 3 | 1,000 | 0,873 | 0,647 |
| 0,01 | 2 | 0,991 | 0,867 | 0,735 |

### 4.4 Stabilitás és gének

- **Jaccard-index a futások között:** átlagosan 0,009 a nem kiegyensúlyozott változatoknál, 0,041–0,047 a kiegyensúlyozottaknál.
- **Leggyakoribb gének** (a két kiegyensúlyozott változat 60 futása alapján):
  - M27891_at (cisztatin C): 17/60, AML-ben magasabb;
  - HG1612-HT1612_at: 8/60, ALL-ben magasabb;
  - M23197_at (CD33): 8/60, AML-ben magasabb;
  - M31523_at (TCF3/E2A): 6/60, ALL-ben magasabb;
  - M84526_at (adipszin): 4/60, AML-ben magasabb.

## 5. Elvárt és kapott

| Elvárt | Kapott | Teljesül |
|---|---|---|
| A VL-GA (kiegyens.) jobb a véletlen keresésnél | a leggyengébb VL-futás F = 0,986 > a legjobb véletlen 0,976 | Igen |
| A klasszikus GA és a tankönyvi VL jobb a véletlen keresésnél | F medián 0,960 és 0,938 vs. 0,968 | **Nem** |
| A VL jobb a memória nélküli kontrollnál (tankönyvi) | 0,938 vs. 0,942, p = 1,0 | **Nem** |
| A VL jobb a kontrollnál (kiegyensúlyozott) | 0,996 vs. 0,996, p = 1,0 | **Nem** |
| A rekombináció nélküli VL-GA versenyképes a klasszikus GA-val | 2 gén vs. 20, p = 8·10⁻⁶ | Igen |
| A kis génhalmaz a teszten is jól osztályoz (≥ 85%) | 0,880 (mind a 2000 gén: 0,971) | Igen |

## 6. Értelmezés

1. **A tankönyvi VL ritka ábrázoláson nem működik.** A flee-mutáció a bitek egyenrangúságát feltételezi. Génkiválasztásnál a bitek túlnyomó része 0, és a vesztesek is ugyanígy ritkák. Ezért a flee-súlyok szinte egyformák, és a VL lényegében véletlen mutációvá válik. Ugyanez a probléma sújtja a klasszikus GA-t is: p_m = 1/L mellett a mutáció szinte csak hozzáad géneket, ezért mindkettő elmarad a véletlen kereséstől is.
2. **A döntő javítás az ábrázoláshoz igazított mutáció, nem a memória.** A kivétel és a betétel szétválasztása 20 helyett 2 génhez vezet tökéletes LOOCV mellett. A VL-memória ehhez ezen az adaton nem tesz hozzá mérhetőt. A medián 1800 vs. 2000 kiértékelés a 0,99-es szintig csak tendencia, nem szignifikáns. A valószínű ok: a Golub-adat két osztálya nagyon könnyen szétválasztható (sok gén önmagában is majdnem tökéletes), így a vesztesekből nincs mit tanulni. A VL előnye nehezebb, több osztályos vagy zajosabb adaton jöhet elő.
3. **Túlillesztés.** 38 tanítómintán 1–2 gén is tökéletes LOOCV-t ad, de a teszten ez csak 0,87–0,88. Ez rosszabb, mint mind a 2000 gén (0,97) vagy a klasszikus GA 20 génje (0,91). λ csökkentése önmagában nem segít: λ = 0 mellett is 0,867 a teszt, mert a fitnesz a tanítóhalmazon telítődik (LOOCV = 1,0), és onnan nincs, ami a jobban általánosító halmaz felé vinné.
4. **Instabil génhalmazok, stabil markerek.** A futások más-más génpárt találnak (Jaccard ≈ 0,04), mert sok, egymással korreláló gén egyformán jó. Néhány gén viszont rendszeresen visszatér, és ezek biológiailag értelmesek:
   - **A CD33 és az E2A (TCF3)** a cikk szövegében is szerepel a 3B ábra informatív génjei között. A szerzők a CD33-at a limfoid és mieloid vonalat elkülönítő sejtfelszíni markerként, az E2A-t ismert onkogénként említik. Nálunk a CD33 az AML-ben (mieloid), az E2A az ALL-ben magasabb, ami ezzel összhangban van. A CD33 klinikai célpont is (gemtuzumab ozogamicin).
   - **A cisztatin C és az adipszin** a szerzők szabadalmában (EP1043676) szerepel az informatív gének között. Magát a 3B ábrát nem tudtam közvetlenül ellenőrizni.
   - **A próbák és gének megfeleltetését** a GenBank-bejegyzések igazolják: M27891 = cisztatin C (CST3), M23197 = CD33, M84526 = adipszin / D komplementfaktor, M31523 = E2A transzkripciós faktor.

## 7. Korlátok és továbblépés

- **Egyetlen tanító/teszt szétválasztás.** 34 tesztminta mellett egy hiba kb. 3 százalékpont. Ismételt (pl. 10×) rétegzett szétválasztás vagy beágyazott keresztvalidáció pontosabb képet adna.
- **Telítődő fitnesz.** A LOOCV 38 mintán gyorsan 1,0 lesz. Egy folytonos margó- vagy valószínűség-alapú fitnesz (pl. log-loss) tovább tudná rangsorolni a tökéletes halmazokat.
- **Nehezebb adat.** Érdemes kipróbálni több osztályos adatot (pl. SRBCT, 4 osztály) vagy kevésbé szeparálható adatot, ahol a vesztesekből van mit tanulni.
- **Extra feladat: kétmemóriás EVL** (ECML/ECMS). Ezt nem implementáltam.

## Források

- Golub, T. R. et al. (1999): Molecular classification of cancer: class discovery and class prediction by gene expression monitoring. *Science* 286, 531–537.
- Golub, T. R. et al.: *Methods for classifying samples and ascertaining previously unknown classes.* EP1043676A2 (az informatív gének listája).
- NCBI GenBank: M27891, M23197, M84526, M31523 (a próbák génjei).
- Sebag, M., Schoenauer, M., Ravisé, C. (1997): Toward civilized evolution: developing inhibitions. *ICGA*, 291–298.
- Borgulya I. (2006): *Optimalizálás evolúciós számításokkal.* Typotex (a virtuális vesztes és az EVL leírása).
- SAPIENTIA EMTE, Bioinformatika kurzus gyakorlótere: „Virtuális vesztes génkiválasztásra” projektleírás és a t12 modul.
