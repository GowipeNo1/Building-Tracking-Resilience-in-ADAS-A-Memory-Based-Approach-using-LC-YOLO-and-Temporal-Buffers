import numpy as np
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression

class PathPredictor:
    def __init__(self, history_limit=15, prediction_steps=10):
        self.history_limit = history_limit
        self.prediction_steps = prediction_steps
        self.poly_features = PolynomialFeatures(degree=2)
        self.model_x = LinearRegression()
        self.model_y = LinearRegression()

    def predict(self, history):
        """
        Predicts future positions based on historical centroids.
        :param history: List of (cx, cy) tuples
        :return: List of predicted (cx, cy) tuples
        """
        if len(history) < 5:
            return []

        # 1. Prepare data
        t = np.array(range(len(history))).reshape(-1, 1)
        x = np.array([p[0] for p in history]).reshape(-1, 1)
        y = np.array([p[1] for p in history]).reshape(-1, 1)

        # 2. Transform time features for polynomial regression
        t_poly = self.poly_features.fit_transform(t)

        # 3. Fit models
        self.model_x.fit(t_poly, x)
        self.model_y.fit(t_poly, y)

        # 4. Predict future
        future_t = np.array(range(len(history), len(history) + self.prediction_steps)).reshape(-1, 1)
        future_t_poly = self.poly_features.transform(future_t)

        pred_x = self.model_x.predict(future_t_poly)
        pred_y = self.model_y.predict(future_t_poly)

        return [(int(px[0]), int(py[0])) for px, py in zip(pred_x, pred_y)]
