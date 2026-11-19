"""
Configuration for LoRA SFT training: adding <segment> prefix to HumanOmniV2.
Key design: LoRA on attention layers only, full loss on the 4-tag target text,
data mixing with replay to preserve context/think/answer capability.
"""

from dataclasses import dataclass, field
from typing import Optional, List


@dataclass
class LoRAConfig:
    """LoRA adapter configuration."""
    rank: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: List[str] = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj",
    ])
    # Optionally also target MLP for more capacity:
    # target_modules: List[str] = field(default_factory=lambda: [
    #     "q_proj", "k_proj", "v_proj", "o_proj",
    #     "gate_proj", "up_proj", "down_proj",
    # ])


@dataclass
class TrainingConfig:
    """Full training configuration."""
    # ── Model ──
    model_path: str = "path/to/pretrained/HumanOmniV2"
    processor_path: str = "path/to/pretrained/HumanOmniV2"

    # ── Data ──
    segment_data_path: str = "data/segment_train.jsonl"   # segment-annotated data
    replay_data_path: str = "data/replay_train.jsonl"     # original QA data (replay)
    replay_ratio: float = 0.4                              # fraction of replay samples per batch
    video_root: str = ""

    # ── Output ──
    output_dir: str = "./output/lora_segment"
    log_every: int = 10

    # ── Training hyperparams ──
    batch_size: int = 1               # per-GPU (video samples are large)
    gradient_accumulation_steps: int = 8
    learning_rate: float = 2e-5       # LoRA typical: 1e-4; we use 2e-5 to be conservative
    lr_scheduler: str = "cosine"
    warmup_ratio: float = 0.05
    weight_decay: float = 0.01
    max_steps: int = 2000
    max_grad_norm: float = 1.0

    # ── Precision & memory ──
    dtype: str = "bfloat16"
    gradient_checkpointing: bool = True
    use_deepspeed: bool = False
    deepspeed_config: Optional[str] = None

    # ── Video processing ──
    max_video_frames: int = 8
    video_fps: float = 1.0

    # ── Distributed training ──
    # (launched via torchrun / torch.distributed.launch)

    # ── Logging ──
    wandb_project: Optional[str] = None
    wandb_run_name: Optional[str] = None
    checkpoint_every: int = 500


@dataclass
class SegmentOutputFormat:
    """
    Single segment time range output.

    Format:
        <segment>{start}-{end}</segment>
    Example:
        <segment>3.5-7.2</segment>
    """
    segment_open: str = "<segment>"
    segment_close: str = "</segment>"
    range_sep: str = "-"
    time_precision: int = 1

    def format_segment(self, start: float, end: float) -> str:
        """Format a single time range: '<segment>3.5-7.2</segment>'."""
        s = f"{start:.{self.time_precision}f}"
        e = f"{end:.{self.time_precision}f}"
        return f"{self.segment_open}{s}{self.range_sep}{e}{self.segment_close}"


# ── Prompt templates ──

SYSTEM_PROMPT_SEGMENT = """You are a helpful assistant. Your primary goal is to deeply analyze and interpret information from available various modalities (image, video, audio, text context) to answer questions with human-like depth and a clear, traceable thought process.

First, identify the relevant temporal segment in the video and output it between the <segment> </segment> tags. Format: start-end (e.g., <segment>3.5-7.2</segment>).

Then, begin by thoroughly understanding the image, video, audio or other available context information, and then proceed with an in-depth analysis related to the question.

In reasoning, it is encouraged to incorporate self-reflection and verification into your reasoning process. You are encouraged to review the image, video, audio, or other context information to ensure the answer accuracy.

Provide your understanding of the image, video, and audio between the <context> </context> tags, detail the reasoning between the <think> </think> tags, and then give your final answer between the <answer> </answer> tags.
"""

SYSTEM_PROMPT_REPLAY = """You are a helpful assistant. Your primary goal is to deeply analyze and interpret information from available various modalities (image, video, audio, text context) to answer questions with human-like depth and a clear, traceable thought process.

Begin by thoroughly understanding the image, video, audio or other available context information, and then proceed with an in-depth analysis related to the question.

In reasoning, it is encouraged to incorporate self-reflection and verification into your reasoning process. You are encouraged to review the image, video, audio, or other context information to ensure the answer accuracy.

Provide your understanding of the image, video, and audio between the <context> </context> tags, detail the reasoning between the <think> </think> tags, and then give your final answer between the <answer> </answer> tags.
"""
