# Perovskite Stability Screening
Predicting the thermodynamic stability of halide perovskite compositions (energy above hull < 0.1eV/atom)
directly from chemical formula, using Materials Project data and composition-based machine learning.

## Motivation
Halide perovskites are widely studied for solar cell and optoelectronic
applications. Understanding their stability is very important before usage in a real-world context.
Before investing in expensive DFT calculations or experimental synthesis when 
finding new candidates, it's useful to screen candidates by predicted
stability using only their chemical formula as a low-cost, high speed prioritization method for testing novel materials.

## Approach
- **Data**: Queried from the Materials Project API, filtered to compositions containing exactly one B-site metal (Pb, Sn, or Ge)
  and at least one halide, with an A-site element present and ≤4 total elements, band gap 0.5–3.0 eV.
  This admits some compositions beyond simple ABX₃ stoichiometry including mixed-anion and more complex substituted structures
  (e.g., compositions containing oxygen alongside halides).
- **Features**: Compositional descriptors from 'matminer' MAGPIE featurizer (elemental statistics: electronegativity, atomic weight, valence counts, etc.).
  Earlier versions also tried the Goldschmidt tolerance factor (V3 only) and the spacegroup number (V4, and as a comparison in V6).
  The point of both of these was to include geometric structural information beyond just the composition.
  Ultimately, they had to be removed: spacegroup as its unknowable structural information for novel, untested, compositions
  and the Goldschmidt tolerance factor due to restriction to ABX3 structure.
- **Models compared**: Random Forest, XGBoost, Ridge Regression, and
  Gaussian Process Regression, plus simple baselines that always predict the median or mean.
  All are scored with nested 5-fold cross-validation, which repeats the hyperparameter search inside each training fold.
  Random Forest and XGBoost came out tied, and V7 uses XGBoost.
- **Target**: `energy_above_hull` (eV/atom) which is the distance from the
  thermodynamic stability hull. Lower values indicate more stable,
  more likely synthesizable compositions. A common threshold for stability is set at 0.1eV/atom.

## Key methodological findings
Two issues surfaced during development:
1. **Feature leakage via spacegroup number.** V4 included the DFT-measured spacegroup number as a feature.
   This is structural information that is unknowable for an uncharacterized candidate composition.
   In V6 we compared every model with and without it. Removing it did not hurt performance, so it is excluded.
   Some composition-derived MAGPIE statistics, built from the elements' reference space groups rather than the
   compound's actual structure, were retained, since they can be computed from the formula alone.
2. **Polymorph degeneracy.** Many compositions have multiple known polymorphs in Materials Project, each with a   
   different hull energy. Since our features are purely compositional,
   different polymorphs of the same formula are indistinguishable to the
   model, meaning duplicate formulas with different target values would
   otherwise feed the model contradictory training signal. We resolve this
   by selecting the lowest-energy polymorph per
   composition, which is also the physically meaningful target for
   stability specifically. This takes the snapshot from 305 rows to 237 unique formulas in V3-V7.
   It also keeps copies of one formula from landing in both the training and test folds, which had inflated earlier scores.
## Results
Nested 5-fold cross-validation on 237 unique formulas, composition features only (V6, mean ± standard deviation across folds):

| Model | R² | MAE (eV/atom) |
|---|---|---|
| Always predict the median | -0.13 ± 0.06 | 0.104 ± 0.029 |
| Always predict the mean | -0.03 ± 0.02 | 0.129 ± 0.020 |
| Ridge Regression (tuned) | -0.17 ± 0.88 | 0.113 ± 0.019 |
| Gaussian Process Regression | 0.27 ± 0.15 | 0.091 ± 0.020 |
| Random Forest (tuned) | 0.47 ± 0.11 | 0.077 ± 0.015 |
| XGBoost (tuned) | 0.47 ± 0.11 | 0.075 ± 0.027 |

- Random Forest and XGBoost are tied within the spread between folds. Both beat the baselines and the other models.
- V7 holds out a hand-picked showcase set of 9 formulas and trains XGBoost on the other 228. On formulas it has not seen
  (nested cross-validation on those 228), the MAE is 0.083 eV/atom against 0.106 for the median.
- As a screen at the 0.1 eV/atom threshold, V7 is right for 86.0% of those formulas. Calling every formula stable would be right for 73.7%.
  It catches 47 of the 60 unstable formulas.
- On the 9 showcase formulas the MAE is 0.042 eV/atom against 0.061 for the median. The largest error is on the one mixed
  halide-oxygen candidate with a high hull energy (NiSn(ClO)₆). Nine formulas are too few to draw general conclusions from.
- XGBoost still overfits. In V6 its training R² is 1.00 and its test R² is 0.43 on a single 80/20 split, with ~130 features and 189 training formulas.
- R² depends heavily on a few very unstable compounds (up to 2.31 eV/atom), so MAE is the steadier number to compare.

## Next Steps
1) Expand dataset to include perovskite structures like Double Perovskites (A₂BB'X₆) etc.
   The current Dataset is quite small, and icluding more possible structures might be helpful for model generalization. 
2) Reintroduce tolerance factor metrics. We removed the Goldschmidt tolerance factor because
   it requires ABX3 structure and we wanted to limit our dataset size less.
   There are other tolerance factor metrics that generalize to different structures and we hope to implement those next.

## File nomenclature and usage
The notebooks, detailed V1-V7, provide my progression of exploration through the project.
The most recent notebook version, V7 is the most updated version, but you can trial other versions to see the progression.
I kept all versions there to showcase the project development. 

## Feedback
This project reflects my ongoing learning in materials informatics and applied ML.
I'd genuinely welcome technical feedback, whether on the modeling choices, the domain framing, or anything I've missed.
   
## Requirements

```bash
pip install -r requirements.txt
```
`requirements.txt` pins the versions used to generate the V3-V7 outputs (Python 3.13). V3-V7 run from the included CSV snapshot.
V1 and V2 query the live API, so their outputs are from the original run and their scores are not comparable with the later versions.

A free Materials Project API key (only needed for V1 and V2, or to re-query live data). Set as `MP_API_KEY` in a `.env` file in the project root.
