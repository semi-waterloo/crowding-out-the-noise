cfg = {
    "data": {
        "dataset": "CIFAR10",
        "input_channels": 3,
        "resize": 32,
        "norm_mean": (0.49139968, 0.48215827, 0.44653124),
        "norm_std": (0.24703233, 0.24348505, 0.26158768),
    },
    "train": {
        "optimizer": {
            "kwargs": {
                "lr": 0.01,
                "momentum": 0.9,
                "weight_decay": 5e-4,
            }
        },
        "lr_schedule": {
            "schedule": "CosineAnnealingLR",
            "kwargs": {
                "T_max": 30,
            }
        }
    },
}
