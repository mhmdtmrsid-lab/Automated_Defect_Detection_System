# Dataset Directory (MVTec AD)

This directory stores the **MVTec Anomaly Detection (MVTec AD)** benchmark dataset locally.  
**Important:** Everything inside `data/` except this `README.md` is ignored by `.gitignore`. Never commit dataset images or archives to Git.

## Expected Folder Layout

Download MVTec AD manually after accepting the license terms on the official MVTec website, and extract it into `data/mvtec_ad/`:

```text
data/
├── README.md
└── mvtec_ad/
    ├── license.txt
    ├── readme.txt
    ├── <category>/                  # 15 categories total (10 object, 5 texture)
    │   ├── train/
    │   │   └── good/                # Defect-free training images (*.png)
    │   ├── test/
    │   │   ├── good/                # Defect-free test images (*.png)
    │   │   └── <defect_type>/       # Defective test images (*.png)
    │   └── ground_truth/
    │       └── <defect_type>/       # Binary pixel masks (<stem>_mask.png)
    └── ...
```

### Categories (15)
- **Object (10):** `bottle`, `cable`, `capsule`, `hazelnut`, `metal_nut`, `pill`, `screw`, `toothbrush`, `transistor`, `zipper`
- **Texture (5):** `carpet`, `grid`, `leather`, `tile`, `wood`

## License & Citation

- **License:** Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (**CC BY-NC-SA 4.0**). See `data/mvtec_ad/license.txt` for full terms.
- **Citations:**
  - P. Bergmann, M. Fauser, D. Sattlegger, and C. Steger, *"MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection,"* in **Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)**, 2019, pp. 9592–9600.
  - P. Bergmann, K. Batzner, M. Fauser, D. Sattlegger, and C. Steger, *"The MVTec Anomaly Detection Dataset: A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection,"* **International Journal of Computer Vision (IJCV)**, vol. 129, pp. 1038–1059, 2021.
