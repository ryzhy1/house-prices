from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.model_selection import KFold


class StackingAveragedModels(BaseEstimator, RegressorMixin, TransformerMixin):
    """Стекинг с out-of-fold предсказаниями для обучения мета-модели"""

    def __init__(self, base_models, meta_model, n_folds: int = 5, random_state: int = 42):
        self.base_models = base_models
        self.meta_model = meta_model
        self.n_folds = n_folds
        self.random_state = random_state

    def fit(self, X, y):
        self.base_models_ = [list() for _ in self.base_models]
        self.meta_model_ = clone(self.meta_model)
        kfold = KFold(n_splits=self.n_folds, shuffle=True, random_state=self.random_state)
        out_of_fold_predictions = np.zeros((X.shape[0], len(self.base_models)))

        for i, model in enumerate(self.base_models):
            for train_index, holdout_index in kfold.split(X, y):
                instance = clone(model)
                instance.fit(X.iloc[train_index], y.iloc[train_index])
                self.base_models_[i].append(instance)
                out_of_fold_predictions[holdout_index, i] = instance.predict(X.iloc[holdout_index])

        self.meta_model_.fit(out_of_fold_predictions, y)
        return self

    def predict(self, X):
        meta_features = np.column_stack([
            np.column_stack([model.predict(X) for model in base_models]).mean(axis=1)
            for base_models in self.base_models_
        ])
        return self.meta_model_.predict(meta_features)
