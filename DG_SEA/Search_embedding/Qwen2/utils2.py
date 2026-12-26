"""Content and style checks for Qwen2-VL."""
import random
import torch
import logging

def data_processing(prompt, response, template, tokenizer):
    inputs = {
        'prompt': prompt,
        'response': response
    }
    inputs = template.format_supervised_sample(inputs)
    prompt_ids = tokenizer(inputs['prompt']).data['input_ids']
    response_ids = tokenizer(inputs['response']).data['input_ids']
    
    input_ids = prompt_ids + response_ids
    labels = [-100] * len(prompt_ids) + response_ids
    attention_mask = [1] * len(input_ids)

    prompt_ids = prompt_ids + [tokenizer.eos_token_id]
    prompt_attention_mask = [1] * len(prompt_ids)

    return input_ids, labels, attention_mask, prompt_ids, prompt_attention_mask

def get_batch(input_ids_list, labels_list, attention_mask_list, Pad_token = 0):
    max_len = max([len(ids) for ids in input_ids_list])
    for i in range(len(input_ids_list)):
        gap = max_len-len(input_ids_list[i])
        input_ids_list[i] = gap * [Pad_token] + input_ids_list[i]
        labels_list[i] = gap * [-100] + labels_list[i]
        attention_mask_list[i] = gap * [0] + attention_mask_list[i]
    input_ids = torch.tensor(input_ids_list, dtype=torch.int64).cuda()
    labels = torch.tensor(labels_list, dtype=torch.int64).cuda()
    attention_mask = torch.tensor(attention_mask_list, dtype=torch.int64).cuda()
    return input_ids, labels, attention_mask

def text_processor(data_dir):

    styles = ['short film', 'scene from a movie', 'computer-generated animation', 'slow-motion shot', 'documentary', 'close-up shot']

    main_prompt = {
        'activity':'Please briefly describe the activity in the video.',
        'product': 'Please briefly describe the product in the video.'
    }
    main_answer_prefix = {
        'activity':'The video shows ',
        'product':'The product in the video is a '
    }
    
    style_prompt = 'What is the genre of the video?'
    style_answer_prefix = 'The video is a '

    p_type = data_dir.get('phrase_type')
    if p_type not in main_prompt:
        p_type = 'activity'

    main_target = data_dir.get('visual_labels', [])
    if not main_target:
        main_target = [word.lower() for word in str(data_dir.get('key_phrase', '')).split() if word.lower() not in ["their", "his", "my", "her"]]

    style = random.choice(styles)

    main_answer = data_dir.get('key_phrase_rewrite', data_dir.get('key_phrase', ''))

    return {
        'target': main_target,
        'main_prompt': main_prompt[p_type],
        'main_answer_prefix': main_answer_prefix[p_type],
        'main_answer': main_answer,
        'style_prompt': style_prompt,
        'style_answer_prefix': style_answer_prefix,
        'style': style
    }

def setup_logger(log_file):
    logger = logging.getLogger('my_logger')
    logger.setLevel(logging.INFO)

    for handler in logger.handlers[:]:
        logger.removeHandler(handler)

    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.INFO)

    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s ')
    file_handler.setFormatter(formatter)

    logger.addHandler(file_handler)

    return logger

def printf(logger,string):
    print(string)
    logger.info(string)

def check_weak_success(word_list, input_string):
    total_elements = len(word_list)

    required_count = total_elements - 1

    count = sum(1 for word in word_list if word in input_string)

    return count >= required_count
