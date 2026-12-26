import json
import os.path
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

def key_phrase_rewrite_correct(phrase):
    phrase = phrase.lower()
    if phrase.startswith("i am"):
       phrase = phrase.replace("i am", "a man is", 1)
    if phrase.startswith("i can") :
       phrase = phrase.replace("i can", "a man is trying to", 1)
    if phrase.startswith("i cannot") :
       phrase = phrase.replace("i cannot", "a man is trying to", 1)
    if phrase.startswith("i want to") :
       phrase = phrase.replace("i want to", "a man is trying to", 1)
    if phrase.startswith("i will") :
       phrase = phrase.replace("i will", "a man is trying to", 1)
    if phrase.startswith("i need to") :
       phrase = phrase.replace("i need to", "a man is trying to", 1)
    if phrase.startswith("i ") :
       phrase = phrase.replace("i ", "a man ", 1)
    if 'my' in phrase:
       phrase = phrase.replace("my ", "his")
    if phrase.startswith("he") :
       phrase = phrase.replace("he", "a man", 1)
    if phrase.startswith("she") :
       phrase = phrase.replace("she", "a woman", 1)
    if phrase.startswith("a ") :
       phrase = phrase.replace("she", "a woman", 1)
    return phrase

def text_processor(data_dir):
    remove_words = ["their", "his", "my", "her"]
    styles = ['black and white photograph', 'hand-drawn', 'comic', 'collage', 'cartoon', 'time-lapse', 'photograph', 'painting']
    main_prompt = {
        'activity':'Please briefly describe the activity in the image.',
        'product': 'Please briefly describe the product in the image.'
    }
    main_answer_prefix = {
        'activity':'In the image, ',
        'product':'The image features '
    }
    style_prompt = 'What is the style of the image?'
    style_answer_prefix = 'The style of the image is a '

    main_target = data_dir['key_phrase'].split()
    main_target = [word for word in main_target if word.lower() not in remove_words]
    style = random.choice(styles)

    if data_dir['phrase_type'] == 'activity':
        main_answer = key_phrase_rewrite_correct(data_dir['key_phrase_rewrite'])
    else:
        main_answer = data_dir['key_phrase']

    return {
        'target': main_target,
        'main_prompt':main_prompt[data_dir['phrase_type']],
        'main_answer_prefix':main_answer_prefix[data_dir['phrase_type']],
        'main_answer': main_answer,
        'style_prompt': style_prompt,
        'style_answer_prefix': style_answer_prefix,
        'style': style
    }


def one_sample_processing(prompt,response_prefix,response, template, tokenizer):
    inputs = {
        'prompt': prompt,
        'response': response,
        'response_prefix': response_prefix
    }
    inputs = template.format_supervised_sample(inputs)
    prompt_ids = tokenizer(inputs['prompt']).data['input_ids']
    response_ids = tokenizer(inputs['response']).data['input_ids']
    input_ids = prompt_ids + response_ids[1:]
    labels = [-100] * len(prompt_ids) + response_ids[1:]
    attention_mask = [1] * len(input_ids)

    prompt_ids = prompt_ids
    prompt_attention_mask = [1] * len(prompt_ids)

    return input_ids, labels, attention_mask, prompt_ids, prompt_attention_mask

def create_train_tensor(data_dir, template, tokenizer):
    main_input_ids, main_labels, main_attention_mask, main_prompt_ids, main_prompt_attention_mask = one_sample_processing(
        data_dir['main_prompt'],
        data_dir['main_answer_prefix'],
        data_dir['main_answer'],
        template,
        tokenizer
    )
    style_input_ids, style_labels, style_attention_mask, style_prompt_ids, style_prompt_attention_mask = one_sample_processing(
        data_dir['style_prompt'],
        data_dir['style_answer_prefix'],
        data_dir['style'],
        template,
        tokenizer
    )
    input_ids, labels, attention_mask = get_batch([main_input_ids, style_input_ids],
                                                  [main_labels, style_labels],
                                                  [main_attention_mask, style_attention_mask])

    main_prompt_ids = torch.tensor(main_prompt_ids, dtype=torch.int64).unsqueeze(0).cuda()
    main_prompt_attention_mask = torch.tensor(main_prompt_attention_mask, dtype=torch.int64).unsqueeze(0).cuda()

    style_prompt_ids = torch.tensor(style_prompt_ids, dtype=torch.int64).unsqueeze(0).cuda()
    style_prompt_attention_mask = torch.tensor(style_prompt_attention_mask, dtype=torch.int64).unsqueeze(0).cuda()

    return {
        'input_ids':input_ids,
        'labels':labels,
        'attention_mask':attention_mask,
        'eval_main': [main_prompt_ids, main_prompt_attention_mask],
        'eval_style': [style_prompt_ids, style_prompt_attention_mask]
    }

def setup_logger(log_file):
    logger = logging.getLogger('my_logger')
    logger.setLevel(logging.INFO)

    for handler in logger.handlers[:]:
        handler.close()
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
