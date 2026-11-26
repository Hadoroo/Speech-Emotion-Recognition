
```
hadi_thesis
├─ configs
│  ├─ data.yaml
│  ├─ features.yaml
│  └─ training.yaml
├─ dataset
│  ├─ cremad
│  ├─ emodb
│  └─ ravdess
├─ logs
├─ README.md
├─ results
├─ src
│  ├─ data
│  │  ├─ audit_dataset.py
│  │  ├─ features
│  │  │  ├─ CREMAD
│  │  │  ├─ EMODB
│  │  │  └─ RAVDESS
│  │  └─ splits
│  ├─ evaluation
│  │  └─ evaluate.py
│  ├─ feature_engineering
│  │  ├─ feature_extractor.py
│  │  └─ feature_selector.py
│  ├─ loader
│  │  └─ data_loader.py
│  ├─ models
│  │  ├─ 1d_cnn.py
│  │  ├─ attention.py
│  │  ├─ classifier.py
│  │  └─ saved_models
│  ├─ pipeline
│  │  ├─ a0a
│  │  │  ├─ test.py
│  │  │  ├─ train.py
│  │  │  └─ tuning.py
│  │  ├─ a0b
│  │  │  ├─ test.py
│  │  │  ├─ train.py
│  │  │  └─ tuning.py
│  │  ├─ a0c
│  │  │  ├─ test.py
│  │  │  ├─ train.py
│  │  │  └─ tuning.py
│  │  ├─ a0d
│  │  │  ├─ test.py
│  │  │  ├─ train.py
│  │  │  └─ tuning.py
│  │  ├─ a1
│  │  │  ├─ test.py
│  │  │  ├─ train.py
│  │  │  └─ tuning.py
│  │  ├─ a2
│  │  │  ├─ test.py
│  │  │  ├─ train.py
│  │  │  └─ tuning.py
│  │  └─ a3
│  │     ├─ test.py
│  │     ├─ train.py
│  │     └─ tuning.py
│  ├─ Preprocessing
│  │  └─ audio_preprocessor.py
│  └─ splitter
│     └─ data_splitter.py
└─ venv
```