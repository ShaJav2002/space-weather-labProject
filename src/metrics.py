import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def evaluate(actual, predicted, last_dst):
    nonzero = actual != 0
    disturbed = actual <= -50
    return {
        "mae_nt": mean_absolute_error(actual, predicted),
        "rmse_nt": np.sqrt(mean_squared_error(actual, predicted)),
        "r2": r2_score(actual, predicted),
        "mape_pct": 100 * np.mean(abs((actual[nonzero] - predicted[nonzero]) / actual[nonzero])),
        "direction_accuracy_pct": 100 * np.mean(np.sign(actual - last_dst) == np.sign(predicted - last_dst)),
        "disturbed_mae_nt": np.mean(abs(actual[disturbed] - predicted[disturbed])),
    }

