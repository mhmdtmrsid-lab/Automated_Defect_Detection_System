# Dataset Directory

This directory stores the benchmark dataset (**MVTec AD**) locally.  
**Important:** Everything inside `data/` except this `README.md` is ignored by `.gitignore`. Never commit dataset images or archives to Git.

## Expected Dataset Placement (Upcoming Phase)

Once MVTec AD is downloaded and extracted, place it under:

```text
data/
├── README.md
└── mvtec_ad/
    ├── bottle/
    ├── cable/
    ├── capsule/
    └── ... (15 MVTec AD categories)
```

Download instructions and preprocessing verification steps will be added in the next phase (Dataset Download & Exploratory Data Analysis).
