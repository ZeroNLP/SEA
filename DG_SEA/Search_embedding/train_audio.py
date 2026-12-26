"""Optimize audio embeddings for Qwen2-Audio."""
from options import get_parser, run

if __name__ == '__main__':
    run(get_parser('audio').parse_args(), 'audio')
