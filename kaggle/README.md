# Kaggle benchmark

Everything for this experiment is in one file, `kaggle_coding.py` (a Google Colab export).
It is meant to be run top to bottom in one Colab session.

## Data
The Kaggle Student Mental Health CSV is not included. The script asks you to upload it
at the start. 101 students, 7 predictors (Age, Gender, Course, Marital_Status,
Specialist_Treatment, Year_of_Study, CGPA).

## What the file does, in order
1. Cleaning and target construction
2. Stratified 70:30 split (seed 42)
3. Preprocessing, 5-fold cross-validation on the 70 development students, model tuning
4. Soft voting and stacking ensembles
5. Pre-test freeze of the models
6. One evaluation of the frozen models on the 31 test students
7. Secondary analyses: 100-seed split sensitivity, Specialist_Treatment ablation
8. Paired stratified bootstrap (20,000 draws)

## Notes
- Some cells appear twice (the pre-test freeze checks), as they were run in the notebook.
- Output files are written to the Colab session and are not stored in this repo.
