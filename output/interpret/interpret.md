# Occlusion attribution: mortality, fm, seed 42

Test split: 4500 admissions, 193 deaths. The contribution of a code is the drop in the mortality logit when that one code is removed from the admission (positive = the code raises predicted risk). It includes the code's pairwise interactions with the rest of the admission. Codes that are the only code of their type in an admission are not removed. Only codes in at least 20 test admissions are ranked.

## Share of total absolute contribution by code type

| type | share |
|---|---|
| conditions | 14.3% |
| procedures | 7.4% |
| drugs | 78.2% |

## Deaths: codes that raise predicted risk most (top 15)

| rank | type | code | description | mean contribution (logit) | admissions |
|---|---|---|---|---|---|
| 1 | drugs | 00409606211 | Morphine Sulfate 1 MG/ML Injectable Solution | +1.738 | 32 |
| 2 | procedures | 9671 | Continuous invasive mechanical ventilation for less than 96 consecutive hours | +0.402 | 84 |
| 3 | drugs | 00409125830 | 1 ML morphine sulfate 4 MG/ML Injection | +0.346 | 33 |
| 4 | drugs | 00338001702 | 250 ML glucose 50 MG/ML Injection | +0.322 | 129 |
| 5 | conditions | 0389 | Unspecified septicemia | +0.289 | 33 |
| 6 | drugs | 00409792337 | 100 ML glucose 50 MG/ML Injection | +0.287 | 56 |
| 7 | drugs | 10019016312 | 1 ML Phenylephrine Hydrochloride 10 MG/ML Injection | +0.285 | 63 |
| 8 | drugs | 00703115303 | 4 ML norepinephrine 1 MG/ML Injection | +0.274 | 35 |
| 9 | drugs | 00409176230 | 1 ML morphine sulfate 2 MG/ML Prefilled Syringe | +0.256 | 55 |
| 10 | procedures | 9604 | Insertion of endotracheal tube | +0.249 | 67 |
| 11 | drugs | 00074781124 | Metronidazole 5 MG/ML Injectable Solution | +0.231 | 21 |
| 12 | drugs | 00074438220 | 20 ML cisatracurium 10 MG/ML Injection [Nimbex] | +0.230 | 20 |
| 13 | conditions | 496 | Chronic airway obstruction, not elsewhere classified | +0.224 | 27 |
| 14 | drugs | 00409198530 | 1 ML lorazepam 2 MG/ML Cartridge | +0.209 | 28 |
| 15 | conditions | 42731 | Atrial fibrillation | +0.206 | 44 |

## Survivors: codes that lower predicted risk most (top 15)

| rank | type | code | description | mean contribution (logit) | admissions |
|---|---|---|---|---|---|
| 1 | drugs | 00056017275 | warfarin sodium 5 MG Oral Tablet [Coumadin] | -0.623 | 442 |
| 2 | drugs | 51079028520 | diazepam 5 MG Oral Tablet | -0.469 | 140 |
| 3 | drugs | 66689036430 |  | -0.455 | 580 |
| 4 | drugs | 00186109239 | 24 HR metoprolol succinate 100 MG Extended Release Oral Tablet [Toprol] | -0.453 | 158 |
| 5 | drugs | 58177000111 | Potassium Chloride 10 MEQ Extended Release Oral Capsule | -0.429 | 786 |
| 6 | drugs | 00054864816 | Acetaminophen 65 MG/ML / Oxycodone Hydrochloride 1 MG/ML Oral Solution [Roxicet] | -0.423 | 152 |
| 7 | drugs | 51079025520 | metoprolol tartrate 25 MG Oral Tablet | -0.421 | 1509 |
| 8 | conditions | 51881 | Acute respiratory failure | -0.414 | 367 |
| 9 | drugs | 51079001920 | Docusate Sodium 100 MG Oral Capsule | -0.411 | 288 |
| 10 | drugs | 00781345295 | cefazolin 200 MG/ML Injectable Solution | -0.401 | 326 |
| 11 | drugs | 00074241612 | Hydromorphone Hydrochloride 4 MG Oral Tablet [Dilaudid] | -0.382 | 210 |
| 12 | drugs | 00025540134 | Zolpidem tartrate 5 MG Oral Tablet [Ambien] | -0.373 | 65 |
| 13 | drugs | 00338067104 | 1000 ML glucose 50 MG/ML / potassium chloride 0.02 MEQ/ML / sodium chloride 4.5 MG/ML Injection | -0.363 | 354 |
| 14 | drugs | 00121048910 | diphenhydramine hydrochloride 2.5 MG/ML Oral Solution | -0.356 | 104 |
| 15 | drugs | 00045152510 | Levofloxacin 500 MG Oral Tablet [Levaquin] | -0.353 | 256 |

## Confident errors

- False positive: true label 0, predicted probability 0.5918. Largest contributions: drugs:00703115303 4 ML norepinephrine 1 MG/ML Injection (+0.36); drugs:10019016312 1 ML Phenylephrine Hydrochloride 10 MG/ML Injection (+0.34); drugs:00338001702 250 ML glucose 50 MG/ML Injection (+0.30); procedures:9604 Insertion of endotracheal tube (+0.26); conditions:51881 Acute respiratory failure (-0.23)
- False positive: true label 0, predicted probability 0.5882. Largest contributions: drugs:00067434504 72 HR scopolamine 0.0139 MG/HR Transdermal System [Transderm Scop] (+0.56); drugs:00409126130 1 ML morphine sulfate 10 MG/ML Injection (+0.33); drugs:00338101102 (+0.28); drugs:00409125830 1 ML morphine sulfate 4 MG/ML Injection (+0.26); drugs:00703115303 4 ML norepinephrine 1 MG/ML Injection (+0.21)
- False positive: true label 0, predicted probability 0.5845. Largest contributions: drugs:00074606211 Morphine Sulfate 1 MG/ML Injectable Solution (+1.27); drugs:00074144304 Norepinephrine 1 MG/ML Injectable Solution [Levophed] (+0.46); procedures:9671 Continuous invasive mechanical ventilation for less than 96 consecutive hours (+0.27); drugs:00009338901 Methylprednisolone 125 MG/ML Injectable Solution [Solu-Medrol] (+0.26); drugs:00074781124 Metronidazole 5 MG/ML Injectable Solution (+0.21)
- False negative: true label 1, predicted probability 0.0037. Largest contributions: drugs:51079001920 Docusate Sodium 100 MG Oral Capsule (-0.38); drugs:58177000104 Potassium Chloride 10 MEQ Extended Release Oral Capsule (-0.28); drugs:51079055271 Bisacodyl 10 MG Rectal Suppository (-0.27); drugs:00338004903 500 ML sodium chloride 9 MG/ML Injection (+0.24); drugs:00054829925 furosemide 40 MG Oral Tablet (-0.23)
- False negative: true label 1, predicted probability 0.0040. Largest contributions: drugs:00409125830 1 ML morphine sulfate 4 MG/ML Injection (+0.52); drugs:66689036430 (-0.47); drugs:58177000111 Potassium Chloride 10 MEQ Extended Release Oral Capsule (-0.46); drugs:00338001702 250 ML glucose 50 MG/ML Injection (+0.44); drugs:51079025520 metoprolol tartrate 25 MG Oral Tablet (-0.41)
- False negative: true label 1, predicted probability 0.0068. Largest contributions: drugs:51079025520 metoprolol tartrate 25 MG Oral Tablet (-0.40); drugs:10019016312 1 ML Phenylephrine Hydrochloride 10 MG/ML Injection (+0.40); drugs:00338001702 250 ML glucose 50 MG/ML Injection (+0.39); drugs:58177020211 24 HR Potassium Chloride 20 MEQ Extended Release Tablet (-0.33); drugs:00338004902 250 ML sodium chloride 9 MG/ML Injection (+0.32)
