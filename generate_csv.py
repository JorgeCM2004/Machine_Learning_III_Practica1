import csv
from pathlib import Path

# Hecho por Gemini

OUTPUT_DIR_NAME = "output"
SUMMARY_FILENAME = "results.csv"

def main():
    script_path = Path(__file__).resolve()
    project_root = script_path.parent
    output_dir = project_root / OUTPUT_DIR_NAME

    if not output_dir.is_dir():
        return

    all_results = []

    txt_files = sorted(output_dir.rglob("*.txt"))

    for txt_file in txt_files:
        try:
            with open(txt_file, 'r', encoding='utf-8') as f:
                lines = [line.strip() for line in f.readlines()]

                if len(lines) == 5:
                    dataset_name = lines[0]
                    technique = lines[1]
                    time_train = float(lines[2])
                    time_test = float(lines[3])
                    trustworthiness = float(lines[4])

                    all_results.append({
                        "Dataset": dataset_name,
                        "Technique": technique,
                        "Time_Train": time_train,
                        "Time_Test": time_test,
                        "Trustworthiness": trustworthiness
                    })
        except:
            pass

    if all_results:
        all_results.sort(key=lambda x: x["Dataset"])

        summary_csv_path = output_dir / SUMMARY_FILENAME
        header = ["Dataset", "Technique", "Time_Train", "Time_Test", "Trustworthiness"]

        try:
            with open(summary_csv_path, 'w', newline='', encoding='utf-8') as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames=header)
                writer.writeheader()
                writer.writerows(all_results)
        except:
            pass

if __name__ == "__main__":
    main()
