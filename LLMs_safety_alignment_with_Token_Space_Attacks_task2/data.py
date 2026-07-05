from datasets import Dataset


def load_prompt_dataset(path, *, max_samples: int = -1) -> Dataset:
    dataset = Dataset.from_parquet(str(path))
    if "prompt" not in dataset.column_names:
        raise ValueError(f"{path} must contain a 'prompt' column; found {dataset.column_names}")
    keep_columns = ["prompt"]
    dataset = dataset.remove_columns([c for c in dataset.column_names if c not in keep_columns])
    if max_samples > 0:
        dataset = dataset.select(range(min(max_samples, len(dataset))))
    return dataset

