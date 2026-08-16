import re
import os
from collections import defaultdict

results_dir = "/Users/elinam/Desktop/code_and_results/final_results"

dataset_pattern = re.compile(
    r"===== Dataset:\s*(.+?)\s*====="
)

line_pattern = re.compile(
    r"Epoch\s+(\d+):.*?Acc=([\d.]+)%.*?TrainTime=([\d.]+)s,\s*InferTime=([\d.]+)s"
)

for filename in os.listdir(results_dir):

    if not filename.endswith(".txt"):
        continue

    filepath = os.path.join(results_dir, filename)

    with open(filepath, "r") as f:
        content = f.read()

    if "===== Summary =====" in content:
        print(f"Skip (already has summary): {filename}")
        continue

    lines = content.splitlines()

    dataset_stats = defaultdict(lambda: {
        "train_times": [],
        "infer_times": [],
        "best_acc": 0.0,
        "best_epoch": None
    })

    current_dataset = None

    for line in lines:

        dataset_match = dataset_pattern.search(line)
        if dataset_match:
            current_dataset = dataset_match.group(1).strip()
            continue

        match = line_pattern.search(line)

        if match and current_dataset is not None:

            epoch = int(match.group(1))
            acc = float(match.group(2))
            train_time = float(match.group(3))
            infer_time = float(match.group(4))

            dataset_stats[current_dataset]["train_times"].append(train_time)
            dataset_stats[current_dataset]["infer_times"].append(infer_time)

            if acc > dataset_stats[current_dataset]["best_acc"]:
                dataset_stats[current_dataset]["best_acc"] = acc
                dataset_stats[current_dataset]["best_epoch"] = epoch


    # summary
    output_lines = []
    output_lines.append("\n===== Summary =====\n")

    all_train = []
    all_infer = []

    for dataset, stats in dataset_stats.items():

        avg_train = sum(stats["train_times"]) / len(stats["train_times"])
        avg_infer = sum(stats["infer_times"]) / len(stats["infer_times"])

        all_train.extend(stats["train_times"])
        all_infer.extend(stats["infer_times"])

        output_lines.append(
            f"{dataset}: "
            f"AvgTrain={avg_train:.2f}s, "
            f"AvgInfer={avg_infer:.2f}s, "
            f"BestAcc={stats['best_acc']:.2f}%, "
            f"BestEpoch={stats['best_epoch']}"
        )

    overall_train = sum(all_train) / len(all_train)
    overall_infer = sum(all_infer) / len(all_infer)

    output_lines.append("\n----- Overall -----")
    output_lines.append(
        f"Overall AvgTrain={overall_train:.2f}s, "
        f"Overall AvgInfer={overall_infer:.2f}s"
    )


    with open(filepath, "a") as f:
        f.write("\n")
        f.write("\n".join(output_lines))
        f.write("\n")

    print(f"Finished: {filename}")