"""Evaluation of fixed numerical representations without internal UMAP."""
from .evaluator import CSAIEvaluator

class PrecomputedCSAIMEvaluator(CSAIEvaluator):
    def _init_umap_model(self):
        self.umap_model = None

    def preprocess_pair(self, training, validation):
        return training, validation
