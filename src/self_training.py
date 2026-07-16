"""
Self-Training and Pseudo-Labeling for Semi-Supervised Learning

Production-quality implementations with confidence thresholding.
"""

from typing import Optional, Union, Tuple
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.semi_supervised import SelfTrainingClassifier, LabelPropagation, LabelSpreading
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SelfTrainedClassifier(BaseEstimator, ClassifierMixin):
    """Self-training classifier with confidence thresholding."""
    
    def __init__(
        self,
        base_estimator=None,
        threshold: float = 0.75,
        max_iter: int = 10,
        random_state: int = 42
    ):
        self.base_estimator = base_estimator or RandomForestClassifier(n_estimators=100, random_state=random_state)
        self.threshold = threshold
        self.max_iter = max_iter
        self.random_state = random_state
        
        self.clf_ = None
        self.classes_ = None
    
    def fit(self, X: np.ndarray, y: np.ndarray, labeled_mask: np.ndarray) -> "SelfTrainedClassifier":
        """
        Fit using self-training.
        
        Args:
            X: Features
            y: Labels (can contain -1 for unlabeled)
            labeled_mask: Boolean mask indicating labeled samples
        """
        X = np.asarray(X)
        y = np.asarray(y)
        labeled_mask = np.asarray(labeled_mask, dtype=bool)
        
        logger.info(f"Labeled samples: {labeled_mask.sum()}, Unlabeled: {(~labeled_mask).sum()}")
        
        # Use sklearn's SelfTrainingClassifier
        self.clf_ = SelfTrainingClassifier(
            base_estimator=clone(self.base_estimator),
            threshold=self.threshold,
            max_iter=self.max_iter,
            verbose=True
        )
        
        # Create labels array with -1 for unlabeled
        y_semi = y.copy()
        y_semi[~labeled_mask] = -1
        
        self.clf_.fit(X, y_semi)
        self.classes_ = self.clf_.classes_
        
        logger.info(f"Self-training complete. Classes: {self.classes_}")
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict labels."""
        if self.clf_ is None:
            raise ValueError("Not fitted")
        return self.clf_.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict probabilities."""
        return self.clf_.predict_proba(X)
    
    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Calculate accuracy."""
        from sklearn.metrics import accuracy_score
        return accuracy_score(y, self.predict(X))


class LabelPropagator:
    """Graph-based label propagation."""
    
    def __init__(self, method: str = 'spreading', kernel: str = 'knn', n_neighbors: int = 7):
        self.method = method
        self.kernel = kernel
        self.n_neighbors = n_neighbors
        self.model_ = None
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> "LabelPropagator":
        """Fit label propagation model."""
        if self.method == 'propagation':
            self.model_ = LabelPropagation(kernel=self.kernel, n_neighbors=self.n_neighbors)
        else:
            self.model_ = LabelSpreading(kernel=self.kernel, n_neighbors=self.n_neighbors)
        
        self.model_.fit(X, y)
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict labels for new data (transductive - uses training data)."""
        # Note: Label propagation is transductive
        # For new data, need to refit with new data included
        raise NotImplementedError("Label propagation is transductive. Refit with new data.")
    
    def get_label_distribution(self) -> np.ndarray:
        """Get label distribution matrix."""
        return self.model_.label_distributions_
