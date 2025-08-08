# TTNet-a-novel-machine-learning-model-for-facial-emotion-detection-using-in-online-learning-systems


 - Data Fer-2013: [Fer-2013](https://www.kaggle.com/datasets/msambare/fer2013)

## Train (CLI)

1. Install deps:

```bash
pip install -r requirements.txt
```

2. Prepare FER2013-style folders (example):

```
./data/
  train/
    angry/
    happy/
    neutral/
    sad/
    fear/
    disgust/
    surprise/
  val/
    angry/
    happy/
    neutral/
    sad/
    fear/
    disgust/
    surprise/
```

3. Run training:

```bash
python train.py --train-dir ./data/train --val-dir ./data/val --output-dir ./outputs --epochs 5
```

Artifacts: `outputs/model.h5`, `outputs/best.weights.h5`, `outputs/training_curves.png`, `outputs/history.json`.
