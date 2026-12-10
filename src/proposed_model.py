"""Lab 4 Task 1: fuse window features with local temporal patterns."""
from keras import Input, Model, layers


def build_model(shape, temporal=True, recent=True):
    window = Input(shape)
    flat = layers.Flatten()(window)
    hidden = layers.Dense(32, activation="relu")(flat)
    branches = [hidden]

    if temporal:
        patterns = layers.Conv1D(8, 3, activation="relu")(window)
        branches.append(layers.GlobalAveragePooling1D()(patterns))
    if recent:
        latest = layers.Cropping1D((shape[0] - 1, 0))(window)
        branches.append(layers.Flatten()(latest))

    features = layers.Concatenate()(branches) if len(branches) > 1 else hidden
    return Model(window, layers.Dense(1)(features))
