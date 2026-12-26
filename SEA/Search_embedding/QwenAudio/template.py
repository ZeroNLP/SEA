
class Qwen2Audio_template:
    system_prompt: str = 'You are a helpful assistant.'
    user_prompt: str = '<|im_start|>user\nAudio 1: <|audio_bos|><|AUDIO|><|audio_eos|>\n{input}<|im_end|>\n'
    assistant_prompt: str = '<|im_start|>assistant\n'
    split_token: str = '<|im_end|>\n<|im_start|>assistant\n'
    separator: str = '<|im_end|>\n<|im_start|>assistant\n'

    def format_supervised_sample(self, raw_sample):
        prompt = raw_sample['prompt']
        answer = raw_sample['response']
        answer_prefix = raw_sample['response_prefix']

        formatted_prompt = (
            f'{self.system_prompt}'
            f'{self.user_prompt.format(input=prompt)}'
            f"{self.assistant_prompt}"
        )

        formatted_answer = (
            f'{self.system_prompt}'
            f'{self.user_prompt.format(input=prompt)}'
            f"{self.assistant_prompt}"
        )

        return_dict = {
            'text': formatted_answer,
            'prompt': formatted_prompt,
            'response': answer_prefix + "'" + answer + "'"
        }
        return  return_dict
