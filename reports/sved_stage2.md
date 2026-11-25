# Stage 2 – Dataset Splitting and Reproducibility

## Student
Ved Singh

## Responsibility
Dataset Splitting and Reproducibility

## Strategy

The dataset is divided into three subsets:

- Training set
- Validation set
- Test set

The project uses a two-step splitting strategy based on `train_test_split()` from scikit-learn.

First, the dataset is divided into:

- 80% Training + Validation
- 20% Test

The remaining 80% is further divided into:

- 75% Training
- 25% Validation

This results in approximately:

| Split | Rows |
|-------|-----:|
| Train | 626 |
| Validation | 209 |
| Test | 209 |

---

## Reproducibility

The random seed is loaded from `params.yaml`.

Current configuration:

- Random Seed = 42

Using the same seed always produces identical splits.

Changing the seed produces different splits.

---

## Target and Features

Target column:

- `yield_qtl_per_acre`

Excluded leakage column:

- `yield_from_mandi_receipt`

The leakage column is removed before model training.

---

## Overlap Verification

Record IDs are checked to ensure that:

- Train and Validation do not overlap.
- Train and Test do not overlap.
- Validation and Test do not overlap.

---

## Testing

The following tests were executed successfully:

- Split size verification
- Reproducibility verification
- Different random seed verification
- No overlap verification

All tests passed successfully.

---

## Result

The dataset splitting implementation is reproducible, configurable through `params.yaml`, prevents target leakage, and produces independent Train, Validation, and Test datasets suitable for downstream model development.