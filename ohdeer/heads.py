"""Linear heads stored as plain .npz (standardise -> logistic regression). No sklearn needed at inference."""
import numpy as np


class LinearHead:
    def __init__(self, path):
        z = np.load(path, allow_pickle=False)
        self.mean, self.scale, self.coef, self.intercept = z['mean'], z['scale'], z['coef'], z['intercept']
        self.classes = [str(c) for c in z['classes']]

    def proba(self, X):
        z = ((X - self.mean) / self.scale) @ self.coef.T + self.intercept
        if z.shape[1] == 1:  # binary sklearn head
            p = 1 / (1 + np.exp(-z[:, 0]))
            return np.stack([1 - p, p], 1)
        z = z - z.max(1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(1, keepdims=True)

    def predict(self, X):
        p = self.proba(X)
        return [self.classes[i] for i in p.argmax(1)], p.max(1)


def save_head(path, scaler, lr):
    np.savez(path, mean=scaler.mean_.astype(np.float32), scale=scaler.scale_.astype(np.float32),
             coef=lr.coef_.astype(np.float32), intercept=lr.intercept_.astype(np.float32),
             classes=np.array([str(c) for c in lr.classes_]))
