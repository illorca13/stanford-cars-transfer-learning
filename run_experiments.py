from train_model import run_experiment

run_experiment(
    experiment_type="from_scratch",
    data_dir="data",
    batch_size=16,
    epochs=8,
    learning_rate=0.001,
    use_augmentation=False,
    save_dir="results"
)

run_experiment(
    experiment_type="feature_extraction",
    data_dir="data",
    batch_size=16,
    epochs=8,
    learning_rate=0.001,
    use_augmentation=False,
    save_dir="results"
)

run_experiment(
    experiment_type="fine_tuning",
    data_dir="data",
    batch_size=16,
    epochs=8,
    learning_rate=0.001,
    use_augmentation=False,
    save_dir="results"
)