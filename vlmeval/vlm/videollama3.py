import logging

import torch
from transformers import AutoModelForCausalLM, AutoProcessor

from .base import BaseModel


def _patch_transformers_for_videollama3():
    import transformers.image_utils as image_utils

    # VideoLLaMA3's custom processor expects `VideoInput`, which is absent in some
    # transformers versions but only used for typing.
    if not hasattr(image_utils, 'VideoInput'):
        image_utils.VideoInput = image_utils.ImageInput


class VideoLLaMA3Chat(BaseModel):
    INSTALL_REQ = False
    INTERLEAVE = True
    VIDEO_LLM = True

    def __init__(
        self,
        model_path: str,
        system_prompt: str | None = None,
        fps: float = 1.0,
        max_frames: int = 180,
        max_new_tokens: int = 1024,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 50,
        do_sample: bool = False,
        attn_implementation: str = 'flash_attention_2',
        torch_dtype=torch.bfloat16,
        device_map='auto',
        **kwargs,
    ):
        super().__init__()
        assert model_path is not None, 'Model path must be provided.'
        self.model_path = model_path
        self.system_prompt = system_prompt
        self.fps = fps
        # Expose an nframe knob so VLMEvalKit can switch this model between
        # fps-based and fixed-frame-count video datasets.
        self.nframe = max_frames
        self.max_frames = max_frames
        self.generation_kwargs = dict(
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            do_sample=do_sample,
        )
        self.generation_kwargs.update(kwargs)

        try:
            _patch_transformers_for_videollama3()
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                trust_remote_code=True,
                device_map=device_map,
                torch_dtype=torch_dtype,
                attn_implementation=attn_implementation,
            )
            self.processor = AutoProcessor.from_pretrained(
                model_path,
                trust_remote_code=True,
            )
        except Exception as err:
            logging.critical(
                'Please ensure VideoLLaMA3 dependencies are installed, especially a compatible '
                'transformers version with trust_remote_code support.'
            )
            raise err

        self.model.eval()
        torch.cuda.empty_cache()

    def _video_sampling_kwargs(self, item):
        explicit_nframe = item.get('nframes', item.get('nframe', None))
        explicit_fps = item.get('fps', None)
        nframe = explicit_nframe if explicit_nframe is not None else getattr(self, 'nframe', None)
        fps = explicit_fps if explicit_fps is not None else getattr(self, 'fps', None)

        if explicit_nframe is not None and explicit_nframe > 0 and explicit_fps is None:
            return {'max_frames': int(explicit_nframe)}

        if nframe is not None and nframe > 0 and (fps is None or fps <= 0):
            return {'max_frames': int(nframe)}

        sampling = {'max_frames': item.get('max_frames', self.max_frames)}
        if fps is not None:
            sampling['fps'] = fps
        return sampling

    def _build_user_content(self, message):
        content = []
        text_chunks = []

        def flush_text():
            if text_chunks:
                content.append({'type': 'text', 'text': ''.join(text_chunks)})
                text_chunks.clear()

        for item in message:
            if item['type'] == 'text':
                text_chunks.append(item['value'])
            elif item['type'] == 'image':
                flush_text()
                content.append({
                    'type': 'image',
                    'image': {'image_path': item['value']},
                })
            elif item['type'] == 'video':
                flush_text()
                video_item = {
                    'type': 'video',
                    'video': {
                        'video_path': item['value'],
                        **self._video_sampling_kwargs(item),
                    },
                }
                content.append(video_item)
            else:
                raise ValueError(f'Unsupported message type: {item["type"]}')

        flush_text()
        if len(content) == 1 and content[0]['type'] == 'text':
            return content[0]['text']
        return content

    def generate_inner(self, message, dataset=None):
        conversation = []
        if self.system_prompt:
            conversation.append({'role': 'system', 'content': self.system_prompt})
        conversation.append({
            'role': 'user',
            'content': self._build_user_content(message),
        })

        # Sync runtime sampling config to the processor. VideoLLaMA3's processor
        # falls back to its own default fps/max_frames when per-video args omit
        # them, which breaks fixed-nframe datasets like 64frame.
        effective_fps = getattr(self, 'fps', None)
        effective_max_frames = getattr(self, 'max_frames', None)
        if effective_fps is None and getattr(self, 'nframe', None):
            effective_max_frames = self.nframe
        if hasattr(self.processor, 'fps'):
            self.processor.fps = effective_fps
        if hasattr(self.processor, 'max_frames') and effective_max_frames is not None:
            self.processor.max_frames = effective_max_frames

        inputs = self.processor(
            conversation=conversation,
            add_system_prompt=not self.system_prompt,
            add_generation_prompt=True,
            return_tensors='pt',
        )

        device = next(self.model.parameters()).device
        inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
        if 'pixel_values' in inputs:
            pixel_dtype = getattr(self.model.config, 'torch_dtype', torch.bfloat16)
            inputs['pixel_values'] = inputs['pixel_values'].to(pixel_dtype)

        with torch.inference_mode():
            output_ids = self.model.generate(**inputs, **self.generation_kwargs)

        response = self.processor.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
        return response
