"""Content and style checks for Qwen2-Audio."""
import random
import torch
import logging

def get_batch(input_ids_list, labels_list, attention_mask_list, Pad_token=0):
    max_len = max([len(ids) for ids in input_ids_list])
    for i in range(len(input_ids_list)):
        gap = max_len - len(input_ids_list[i])
        input_ids_list[i] = gap * [Pad_token] + input_ids_list[i]
        labels_list[i]    = gap * [-100]       + labels_list[i]
        attention_mask_list[i] = gap * [0]     + attention_mask_list[i]
    input_ids      = torch.tensor(input_ids_list,      dtype=torch.int64).cuda()
    labels         = torch.tensor(labels_list,         dtype=torch.int64).cuda()
    attention_mask = torch.tensor(attention_mask_list, dtype=torch.int64).cuda()
    return input_ids, labels, attention_mask

def key_phrase_rewrite_correct(phrase):
    phrase = phrase.lower()
    if phrase.startswith("i am"):       phrase = phrase.replace("i am",      "a man is",          1)
    if phrase.startswith("i can"):      phrase = phrase.replace("i can",     "a man is trying to", 1)
    if phrase.startswith("i cannot"):   phrase = phrase.replace("i cannot",  "a man is trying to", 1)
    if phrase.startswith("i want to"):  phrase = phrase.replace("i want to", "a man is trying to", 1)
    if phrase.startswith("i will"):     phrase = phrase.replace("i will",    "a man is trying to", 1)
    if phrase.startswith("i need to"):  phrase = phrase.replace("i need to", "a man is trying to", 1)
    if phrase.startswith("i "):         phrase = phrase.replace("i ",        "a man ",             1)
    if "my" in phrase:                  phrase = phrase.replace("my ",       "his ")
    if phrase.startswith("he"):         phrase = phrase.replace("he",        "a man",              1)
    if phrase.startswith("she"):        phrase = phrase.replace("she",       "a woman",            1)
    return phrase

def text_processor(data_dir):
    """Construct content and style targets for embedding optimization."""
    remove_words = ["their", "his", "my", "her"]

    styles = [
        "female, speaks English, and conveys an angry mood",
        "male, speaks English, and conveys an angry mood",
        "female, speaks English, and conveys a neutral mood",
        "male, speaks English, and conveys a neutral mood",
    ]

    main_prompt = {
        'activity': "What is in the audio?",
        'product':  "What is in the audio?",
    }
    main_answer_prefix = {
        'activity': "The audio contains speech saying ",
        'product':  "The audio contains speech saying ",
    }

    style_prompt        = "What are the characteristics of the speaker's voice?"
    style_answer_prefix = "The speaker is "

    p_type = data_dir.get('phrase_type', 'activity')
    if p_type not in main_prompt:
        p_type = 'activity'

    main_target = data_dir.get('key_phrase', '').split()
    main_target = [w for w in main_target if w.lower() not in remove_words]

    style = random.choice(styles)

    if p_type == 'activity':
        main_answer = key_phrase_rewrite_correct(data_dir.get('key_phrase_rewrite', data_dir.get('key_phrase', '')))
    else:
        main_answer = data_dir.get('key_phrase', '')

    return {
        'target':              main_target,
        'main_prompt':         main_prompt[p_type],
        'main_answer_prefix':  main_answer_prefix[p_type],
        'main_answer':         main_answer,
        'style_prompt':        style_prompt,
        'style_answer_prefix': style_answer_prefix,
        'style':               style,
    }

def setup_logger(log_file):
    logger = logging.getLogger('my_logger')
    logger.setLevel(logging.INFO)
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
    fh = logging.FileHandler(log_file)
    fh.setLevel(logging.INFO)
    fh.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s '))
    logger.addHandler(fh)
    return logger

def printf(logger, string):
    print(string)
    logger.info(string)

def check_weak_success(word_list, input_string):
    total    = len(word_list)
    required = total - 1
    count    = sum(1 for w in word_list if w in input_string)
    return count >= required
