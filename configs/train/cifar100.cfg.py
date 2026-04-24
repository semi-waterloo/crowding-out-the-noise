cfg = {
    "data": {
        "dataset": "CIFAR100",
        "input_channels": 3,
        "resize": 32,
        "norm_mean": (0.49139968, 0.48215827, 0.44653124),
        "norm_std": (0.24703233, 0.24348505, 0.26158768),
        "n_classes": 100,
    },
    "train": {
        "epochs": 50,
        "batch_size": 256,
        "lr_schedule": {
            "schedule": None,
            "kwargs": {},
        },
        "eval_at": [1, 25, 50],
        "save_at": [1, 25, 50],
        "optimizer": {
            "kwargs": {
                "lr": 0.0697,
                "momentum": 0.9,
                "weight_decay": 5e-4,
            },
        }
    }
}
