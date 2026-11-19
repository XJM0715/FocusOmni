"""
Merge LoRA adapter into base model and save as a standalone checkpoint.
After this, the model can be loaded directly without peft.

Usage:
  python merge_lora.py \
      --base_model path/to/HumanOmniV2 \
      --lora_path ./output/lora_segment/best \
      --output path/to/HumanOmniV2-4tag-segment
"""

import os, argparse, torch
from transformers import Qwen2_5OmniThinkerForConditionalGeneration, Qwen2_5OmniProcessor
from peft import PeftModel

parser = argparse.ArgumentParser()
parser.add_argument('--base_model', type=str, default='path/to/pretrained/HumanOmniV2')
parser.add_argument('--lora_path', type=str, required=True)
parser.add_argument('--output', type=str, required=True,
                    help='Directory to save the merged full model')
args = parser.parse_args()

dtype = torch.bfloat16
print(f'Loading base model: {args.base_model}')
model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
    args.base_model, torch_dtype=dtype, local_files_only=True,
)

print(f'Loading LoRA: {args.lora_path}')
model = PeftModel.from_pretrained(model, args.lora_path)

print('Merging LoRA into base weights...')
model = model.merge_and_unload()

print(f'Saving merged model to: {args.output}')
os.makedirs(args.output, exist_ok=True)
model.save_pretrained(args.output)

# Also copy the processor
print('Copying processor...')
processor = Qwen2_5OmniProcessor.from_pretrained(
    args.base_model, use_fast=False, local_files_only=True,
)
processor.save_pretrained(args.output)

print('Done.')
print(f'Load with: Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained("{args.output}")')
