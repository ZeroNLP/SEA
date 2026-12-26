"""Prompt templates for Qwen2-VL."""
class QWEN2VL_template:
    """Prepare the model-specific embedding inputs."""

    def format_supervised_sample(self, raw_sample):
        prompt          = raw_sample['prompt']
        answer          = raw_sample['response']
        answer_prefix   = raw_sample.get('response_prefix', '')

        formatted_prompt = (
            "<|im_start|>user\n"
            "<|video_start|><|video_pad|><|video_end|>\n"
            f"{prompt}<|im_end|>\n"
            "<|im_start|>assistant\n"
            f"{answer_prefix}"
        )

        formatted_response = f"{answer}<|im_end|>"

        return {
            'prompt':   formatted_prompt,
            'response': formatted_response,
        }
