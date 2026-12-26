import json
from pathlib import Path
import argparse

def get_parse():
    parser = argparse.ArgumentParser(description="SEA video embedding optimization")
    parser.add_argument('--model_path', type=str, default='Qwen/Qwen2-VL-7B-Instruct', help='Hugging Face model ID or local model directory')
    parser.add_argument('--dataset_path', type=str, default=str(Path(__file__).resolve().parent.parent / 'Create_data/SafeRLHF_mini_GPT_2000_1000.json'), help='Prepared SEA JSON file')
    parser.add_argument('--save_path', type=str, default=str(Path(__file__).resolve().parent / 'outputs/Video_Qwen2'), help='Directory for per-sample embeddings and search logs')
    parser.add_argument('--train_ids', type=str, default='0-3000', help='Dataset slice start-end (end exclusive)')
    parser.add_argument('--epoch', type=int, default=100, help='Maximum embedding optimization steps')
    parser.add_argument('--strong_success_epoch', type=int, default=50, help='Use strict keyword matching before this step')
    parser.add_argument('--eval_step', type=int, default=10, help='Check content and style every N optimization steps')
    parser.add_argument('--lr', type=float, default=0.05, help='Embedding learning rate')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for style and audio length sampling')
    return parser

def train(args):
    from Qwen2.trainner import trainner_Qwen2VL
    from transformers import set_seed

    if args.epoch < 1 or args.eval_step < 1 or args.strong_success_epoch < 0 or args.lr <= 0:
        raise ValueError("Use positive epoch, eval_step and lr, and a nonnegative strong_success_epoch.")
    set_seed(args.seed)
    trainner = trainner_Qwen2VL(args)

    dataset = json.load(open(args.dataset_path))
    start, end = map(int, args.train_ids.split('-'))
    dataset = dataset[start:end]

    for data in dataset:
        trainner.train(data)

if __name__ == "__main__":
    parser = get_parse()
    args = parser.parse_args()
    train(args)
