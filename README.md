# Semi-Supervised ML Lab 🏷️

**Professional machine learning repository showcasing semi-supervised learning techniques**

Advanced implementations of label propagation, self-training, and pseudo-labeling for scenarios with limited labeled data.

## 🚀 Features

- **Label Propagation**: Graph-based semi-supervised learning
- **Self-Training**: Iterative pseudo-labeling with confidence thresholds
- **Pseudo-Labeling**: Deep learning approach for semi-supervised classification
- **Active Learning**: Sample selection strategies for labeling
- **Production Code**: Type hints, logging, comprehensive evaluation

## 📁 Project Structure

```
semi-supervised-ml-lab/
├── src/
│   ├── label_propagation.py
│   ├── self_training.py
│   ├── pseudo_labeling.py
│   └── utils.py
├── notebooks/
│   ├── 01_label_propagation.ipynb
│   └── 02_self_training.ipynb
├── demos/
│   └── semi_supervised_demo.py
├── requirements.txt
└── README.md
```

## 🎓 Quick Start

```python
from src.self_training import SelfTrainedClassifier
from sklearn.datasets import make_classification

# Generate data with few labeled samples
X, y = make_classification(n_samples=1000, n_features=20)
labeled_mask = np.random.rand(1000) < 0.1  # Only 10% labeled

# Train with self-training
clf = SelfTrainedClassifier(base_estimator='random_forest')
clf.fit(X, y, labeled_mask)

# Evaluate
accuracy = clf.score(X[~labeled_mask], y[~labeled_mask])
print(f"Unlabeled data accuracy: {accuracy:.4f}")
```

## 📊 Algorithms

- ✅ Label Propagation / Label Spreading
- ✅ Self-Training with confidence thresholding
- ✅ Pseudo-Labeling for neural networks
- ✅ Co-Training with multiple views

## 👨‍💻 Author

**M1nz** - ML Engineer & AI Consultant  
GitHub: https://github.com/m1nz1e
