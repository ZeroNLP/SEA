"""Optimize video embeddings for Qwen2-VL or Qwen3-VL."""
from options import get_parser, run

if __name__ == '__main__':
    run(get_parser('video').parse_args(), 'video')
