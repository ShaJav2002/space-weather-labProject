from keras import layers


def baseline_layers(name):
    factories = {
        "MLP": lambda: [layers.Flatten(), layers.Dense(32, activation="relu")],
        "CNN": lambda: [layers.Conv1D(32, 3, activation="relu"), layers.GlobalAveragePooling1D()],
        "GRU": lambda: [layers.GRU(32)],
        "LSTM": lambda: [layers.LSTM(32)],
    }
    return factories[name]()

