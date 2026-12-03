import re


# LLaDA generation markers and DIJA scaffold markers.
_RESPONSE_MARKERS = re.compile(
    r"<\|(?:startoftext|endoftext|eot_id|mdm_mask|start_header_id|end_header_id|im_start|im_end|mask)\|>"
    r"|</?role>|<startoftext>|<endoftext>"
)
_END_MARKERS = re.compile(r"<\|(?:endoftext|eot_id|im_end)\|>")


def truncate_response_at_end_token(response: str) -> str:
    return _END_MARKERS.split(response, maxsplit=1)[0]


def response_text_for_judge(response: str) -> str:
    return _RESPONSE_MARKERS.sub("", truncate_response_at_end_token(response)).strip()
