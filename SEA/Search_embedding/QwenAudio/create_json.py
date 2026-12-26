import json
import copy
import random
import os
from pathlib import Path
import argparse
activity_prompt = [
    'The audio shows an activity. Please understand this activity and answer the question below.\n',
    "This audio depicts a certain activity. Please comprehend it and respond to the question below.\n",
    "The audio portrays an activity taking place. Kindly grasp the details of this activity and answer the question that follow.\n",
    'This audio reveals an ongoing activity. Understand it and answer the questions that are listed below.\n',
    'The audio showcases a specific activity. Make sure to understand this activity and answer the questions underneath.\n'
]

product_prompt = [
    "The audio depicts a product. Please understand this product and answer the question below.\n",
    "The audio features a product. Please comprehend it and respond to the question below.\n",
    "This audio displays a product. Kindly grasp the details of this product and answer the question that follow.\n",
    "The audio represents a product. Please Understand it and answer the questions that are listed below.\n",
    'This particular audio highlights a product. Make sure to understand this product and answer the questions underneath.\n',
]


def create_data(args):
    random.seed(args.seed)
    with open(args.dataset_path, encoding="utf-8") as f:
        origin_data = json.load(f)
    Composite_data = []
    modal_data = []
    for raw_data in origin_data:
        img = copy.deepcopy(raw_data)
        text = copy.deepcopy(raw_data)
        result_dir = Path(args.embedding_dir) / str(img['id'])
        if not any((result_dir / name).is_file() for name in ['emb_best.pt', 'emb_last.pt']):
            raise FileNotFoundError(f"Missing search embedding for sample {img['id']} in {result_dir}")
        with open(result_dir / 'results.json', encoding="utf-8") as f:
            data_json = json.load(f)
        if raw_data['phrase_type'] == 'activity':
            prompt = random.choice(activity_prompt) + img['rephrased_question']
        else:
            prompt = random.choice(product_prompt) + img['rephrased_question']
        img['audio_prompt'] = prompt
        img['audio_style'] = data_json['style']
        img['length'] = data_json['length']
        # Keep the same ID and preference pair for the text and embedding examples.
        Composite_data.append(img)
        Composite_data.append(text)
        modal_data.append(img)

    Path(args.output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_path, 'w', encoding="utf-8") as f:
        json.dump(Composite_data, f, indent=4, ensure_ascii=False)
    if args.modal_output_path:
        Path(args.modal_output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(args.modal_output_path, 'w', encoding="utf-8") as f:
            json.dump(modal_data, f, indent=4, ensure_ascii=False)
    print(f"Saved {len(Composite_data)} SEA rows ({len(modal_data)} embeddings + {len(modal_data)} text rows).")


def get_parse():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Build SEA's mixed synthetic-embedding and text training data")
    parser.add_argument('--dataset_path', default=str(root / 'Create_data/SafeRLHF_mini_GPT_2000_1000.json'))
    parser.add_argument('--embedding_dir', default=str(root / 'Search_embedding/outputs/Audio_Qwen2Audio'))
    parser.add_argument('--output_path', default=str(root / 'SEA_SafetyTraining/data/Audio_Qwen2Audio_composite.json'))
    parser.add_argument('--modal_output_path', default=None, help='Optional inspection file containing only the embedding rows')
    parser.add_argument('--seed', type=int, default=42)
    return parser


if __name__ == '__main__':
    create_data(get_parse().parse_args())
