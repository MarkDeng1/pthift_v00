import json
import os

from datasets import load_dataset


DATASET_NAME = "vera365/lexica_dataset"
CACHE_DIR = "./.cache"
OUTPUT_DIR = "./lexica_dataset"


def create_json_file(data_split, split_name: str) -> None:
    data_list = []
    for item in data_split:
        data_list.append(
            {
                "promptid": item["promptid"],
                "image": f"./lexica_dataset/{split_name}/{item['id']}.jpg",
                "width": item["width"],
                "height": item["height"],
                "conversations": [
                    {
                        "from": "human",
                        "value": (
                            "<image>\nWrite an image prompt for this image with details "
                            "about the surrounding. Include color and details about all "
                            "of variables. If the image involves an artistic style or "
                            "inspiration from an artist, explicitly mention the artist "
                            "name."
                        ),
                    },
                    {
                        "from": "gpt",
                        "value": item["prompt"],
                    },
                ],
            }
        )

    output_path = os.path.join(OUTPUT_DIR, f"{split_name}.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data_list, f, ensure_ascii=False, indent=2)


def main() -> None:
    raw_dataset = load_dataset(DATASET_NAME, cache_dir=CACHE_DIR)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Generate JSON files for both splits to match the saved images.
    create_json_file(raw_dataset["train"], "train")
    create_json_file(raw_dataset["test"], "test")


if __name__ == "__main__":
    main()
