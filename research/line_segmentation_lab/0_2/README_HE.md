# KITAV Line Segmentation Lab 0.2.0
מעבדת מחקר נפרדת לחלוקת כתב יד עברי לשורות.

- Seven synthetic ground-truth scenarios.
- Thresholding, binary blocks, connected ink components, conservative component-role hints.
- Column/gutter detection before RTL grouping.
- Bipartite Graph/Path-Cover and region-local second-order RTL DP.
- Global projection baseline.
- 9 unit tests.

Run locally:
`python -m pip install -r requirements.txt`
`python run_lab.py`
`python -m unittest -v test_lab.py`

The source ZIP in this directory includes the experiment code and the pinned 0.6.5 baseline helper modules. The full local experiment ZIP contains representative overlays and metrics.
Everything in this lab is synthetic. No private user documents, handwriting crops, OCR text, or model files are included.
