# Breast Cancer Wisconsin (Diagnostic)

Source: Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1993). [Breast Cancer Wisconsin (Diagnostic)](https://doi.org/10.24432/C5DW2B). UCI Machine Learning Repository. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The 30 measurements summarize cell nuclei in digitized fine-needle aspirate images. Each of ten descriptors has a mean, standard error and worst value. The classifier reads these numbers directly.

The CSV was exported with scikit-learn 1.5.2. Original identifiers are omitted. The zero-based row number indexes that export. The diagnosis is recoded to 1 for malignant and 0 for benign. A stratified split column is added for reproducibility. Only the 30 measurements enter the models. The dataset retains its CC BY 4.0 license.

Run `python dataset.py` to regenerate this file from the dataset bundled in scikit-learn.
