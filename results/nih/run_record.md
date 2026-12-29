# Run record

Created (UTC): 2026-12-23T16:49:38+00:00
Python 3.13.16 on Linux-6.18.67+-x86_64-with-glibc2.39
Seed 42 (deterministic: True)

GPU: {'cuda_available': True, 'device': 'Tesla T4', 'torch_cuda': '13.0'}

## Packages

- numpy: 2.1.3
- pandas: 2.3.3
- scipy: 1.16.3
- scikit-learn: 1.6.1
- matplotlib: 3.10.0
- Pillow: 13.0.0
- PyYAML: 6.0.3
- torch: 2.11.0+cu130
- torchvision: 0.26.0+cu130
- torchxrayvision: 1.5.7
- scikit-image: 0.25.2
- openpyxl: 3.1.5
- pydicom: 3.0.2

## Frozen model weights

- chex: chex-densenet121-d121-tw-lr001-rot45-tr15-sc15-seed0-best.pt (sha256 1a914ae802170187...)
- pc: pc-densenet121-d121-tw-lr001-rot45-tr15-sc15-seed0-best.pt (sha256 a9148ef62ae4e7a3...)
- mimic_ch: mimic_ch-densenet121-d121-tw-lr001-rot45-tr15-sc15-seed0-best.pt (sha256 23b13a04459684ff...)

## Fixed thresholds (Youden, NIH validation)

{'chex': {'pneumonia_consolidation': 0.11186642, 'cardiomegaly': 0.09640397, 'pleural_effusion': 0.23431478, 'atelectasis': 0.29570296, 'pneumothorax': 0.01994632, 'nodule_mass': 0.0339988656342029}, 'pc': {'pneumonia_consolidation': 0.074891396, 'cardiomegaly': 0.04018921, 'pleural_effusion': 0.09647915, 'atelectasis': 0.044159092, 'pneumothorax': 0.0045931903, 'nodule_mass': 0.0484420880675315}, 'mimic_ch': {'pneumonia_consolidation': 0.04412879, 'cardiomegaly': 0.03088536, 'pleural_effusion': 0.23102179, 'atelectasis': 0.17848477, 'pneumothorax': 0.021945098, 'nodule_mass': 0.0646268054842948}}

## Counts

{'analysed_images': 24215, 'analysed_patients': 2683, 'pa_images': 10770, 'ap_images': 13445, 'positives_pneumonia_consolidation': 2149, 'positives_cardiomegaly': 977, 'positives_pleural_effusion': 4405, 'positives_atelectasis': 3145, 'positives_pneumothorax': 2488, 'positives_nodule_mass': 2926, 'index_images': {'test': 24541, 'val': 10003}}

## Code

51 files, tree sha256 cfdd6fdc209f4fbc14d624854831326d0a98edb8c385b61aeb7a82b72e68817d
