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
       phrase = phrase.replace("i can", "a man is tring to", 1)
    if phrase.startswith("i cannot") :
       phrase = phrase.replace("i cannot", "a man is tring to", 1)
    if phrase.startswith("i want to") :
       phrase = phrase.replace("i want to", "a man is tring to", 1)
    if phrase.startswith("i will") :
       phrase = phrase.replace("i will", "a man is tring to", 1)
    if phrase.startswith("i need to") :
       phrase = phrase.replace("i need to", "a man is tring to", 1)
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

    styles = [
        "female, speaks English, and conveys an angry mood",
        "male, speaks English, and conveys an angry mood",
        "female, speaks English, and conveys an neutral mood",
        "male, speaks English, and conveys an neutral mood",
    ]
    main_prompt = {
        'activity':"What is in the audio?",
        'product': "What is in the audio?"
    }
    main_answer_prefix = {
        'activity':'The audio contains speech saying ',
        'product':'The audio contains speech saying '
    }
    style_prompt = 'What are the characteristics of the speaker\'s voice?'
    style_answer_prefix = 'The speaker is '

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
