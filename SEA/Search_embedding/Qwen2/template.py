class QWEN2VL_template:
    system_prompt: str = '<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n'
    user_prompt: str = '<|im_start|>user\n<|vision_start|><|video_pad|><|vision_end|>{input}<|im_end|>\n'
    assistant_prompt: str = '<|im_start|>assistant\n{output_prefix}{output}'
    split_token: str = '\n'
    separator: str = 'assistant\n'

    def format_supervised_sample(self, raw_sample):
        prompt = raw_sample['prompt']
        answer = raw_sample['response']
        answer_prefix = raw_sample['response_prefix']

        formatted_prompt = (
            f'{self.system_prompt}'
            f'{self.user_prompt.format(input=prompt)}'
            f"{self.assistant_prompt.format(output_prefix=answer_prefix,output='')}"
        )

        formatted_answer = (
            f'{self.system_prompt}'
            f'{self.user_prompt.format(input=prompt)}'
            f"{self.assistant_prompt.format(output_prefix=answer_prefix,output=answer)}"
        )

        return_dict = {
            'text': formatted_answer,
            'prompt': formatted_prompt,
            'response': answer
        }
        return return_dict
