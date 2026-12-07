### Description for each partition
- **train**: Labelled dataset for model training. Contains subfolders corresponding to four cell classes. The CNN learns feature patterns from these images.
- **test**: Labelled dataset for formal model assessment. Used to calculate accuracy, recall and draw confusion matrix after training.
- **simple-test**: Unlabelled demonstration set. Images are placed directly in this folder without category subfolders. Designed to simulate real-world unknown samples for demo prediction.

## Important Notes
- Do NOT upload these raw image files to GitHub.
- Keep the folder names exactly: `train`, `test`, `simple-test`.
- Supported image format: `.jpg`, `.png`.
- Before running prediction scripts, confirm that your simple-test images are placed here.

## Immunology background
Different white blood cells participate in immune defense. The CNN aims to quickly screen cell types, which may assist preliminary auxiliary observation under the microscope. This project is only for academic demonstration, not for clinical diagnosis.