"""Run the Week 4 agent loop with a real local PyTorch/CUDA model."""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path

from tiny_llm import agent


_HF_MODEL_SHORTCUTS = {
    "qwen3-0.6b": "Qwen/Qwen3-0.6B",
    "qwen3-1.7b": "Qwen/Qwen3-1.7B",
    "qwen3-4b": "Qwen/Qwen3-4B",
    "qwen3-8b": "Qwen/Qwen3-8B",
    "qwen3-30b-a3b": "Qwen/Qwen3-30B-A3B",
    "qwen3-moe-30b-a3b": "Qwen/Qwen3-30B-A3B",
}


def resolve_model_name(model_name: str) -> str:
    return _HF_MODEL_SHORTCUTS.get(model_name.lower(), model_name)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Explore the current Week 4 agent with a real local model."
    )
    parser.add_argument("task", nargs="+", help="one natural-language goal")
    parser.add_argument(
        "--root",
        required=True,
        type=Path,
        help="pre-created disposable workspace containing no secrets",
    )
    parser.add_argument("--model", default="Qwen/Qwen3-4B")
    parser.add_argument("--device", choices=["cpu", "cuda", "gpu"], default="cuda")
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument(
        "--allow-writes",
        action="store_true",
        help="enable approved write_file and edit_file calls",
    )
    parser.add_argument(
        "--allow-command",
        action="append",
        default=[],
        metavar="COMMAND",
        help="allow one exact command; repeat to allow another",
    )
    parser.add_argument(
        "--receipt-log",
        type=Path,
        metavar="RELATIVE_PATH",
        help="append effect receipts to this workspace-relative JSONL path",
    )
    return parser


def parse_allowed_commands(values: list[str]) -> tuple[tuple[str, ...], ...]:
    commands = []
    for value in values:
        command = tuple(shlex.split(value))
        if not command:
            raise ValueError("--allow-command must not be empty")
        commands.append(command)
    return tuple(commands)


def receipt_path(root: Path, raw: Path | None) -> Path | None:
    if raw is None:
        return None
    if raw.is_absolute() or ".." in raw.parts or not raw.name:
        raise ValueError("--receipt-log must be a workspace-relative file path")
    path = root.joinpath(raw)
    if not path.parent.is_dir():
        raise ValueError("--receipt-log parent directory must exist")
    return path


def confirm_tool(action) -> bool:
    payload = {"tool": action.tool, **action.arguments}
    print("\napproval requested> " + json.dumps(payload, sort_keys=True))
    if action.tool == "run_command":
        print("warning> an allowed command is not confined by the workspace boundary")
        print(
            "warning> approved commands may create or change additional filesystem "
            "paths; command receipts record the command and result, not a complete "
            "filesystem diff"
        )
    if not sys.stdin.isatty():
        print("approval denied> interactive confirmation requires a TTY")
        return False
    try:
        answer = input("approve this effect? [y/N] ")
    except EOFError:
        print("\napproval denied> no answer received")
        return False
    approved = answer.strip().casefold() in {"y", "yes"}
    print("approval> " + ("yes" if approved else "no"))
    return approved


def show_event(agent, event) -> None:
    print(f"\n[{event.step}] model> {event.response}")
    if isinstance(event.action, agent.ToolAction):
        payload = {"tool": event.action.tool, **event.action.arguments}
        print("action> " + json.dumps(payload, sort_keys=True))
    if event.result is not None:
        print(f"observation> {event.result}")


def show_file_tool_changes(paths) -> None:
    print("file-tool changes> " + json.dumps(list(paths)))


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    task = " ".join(args.task).strip()
    if not task:
        parser.error("task must not be empty")
    if args.max_steps <= 0 or args.max_tokens <= 0:
        parser.error("generation limits must be positive")
    if not args.root.is_dir():
        parser.error("--root must be a pre-created directory")
    try:
        commands = parse_allowed_commands(args.allow_command)
        policy = agent.ToolPolicy(
            args.root,
            allow_writes=args.allow_writes,
            allowed_commands=commands,
        )
        log_path = receipt_path(policy.root, args.receipt_log)
        store = agent.ReceiptStore(log_path)
    except ValueError as error:
        parser.error(str(error))

    workspace = agent.Workspace(policy, confirm_tool, store)
    limits = agent.AgentLimits(max_steps=args.max_steps)
    model_name = resolve_model_name(args.model)
    device = "cuda" if args.device in ("cuda", "gpu") else "cpu"

    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but no GPU is available")
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        hf_model = (
            AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype)
            .to(device)
            .eval()
        )
    except Exception as error:
        parser.exit(1, f"error: could not load local model {model_name}: {error}\n")

    @torch.inference_mode()
    def generate(messages):
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=args.enable_thinking,
        )
        encoded = tokenizer(
            prompt,
            return_tensors="pt",
            add_special_tokens=False,
        ).to(device)
        output_ids = hf_model.generate(
            **encoded,
            max_new_tokens=args.max_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
        prompt_len = encoded["input_ids"].shape[1]
        return tokenizer.decode(
            output_ids[0, prompt_len:],
            skip_special_tokens=True,
        )

    print("model> " + model_name)
    print("workspace> " + str(policy.root))
    print("goal> " + task)
    print("tools> " + ", ".join(sorted(workspace.available_tools)))
    if log_path is not None:
        print("receipt log> " + str(log_path))

    result = agent.run_agent(
        task,
        generate,
        workspace,
        limits,
        lambda event: show_event(agent, event),
    )

    if result.completed:
        print("\nfinished> " + (result.final or ""))
    else:
        print("\nstopped> " + result.reason)
    show_file_tool_changes(workspace.modified_files)
    return 0 if result.completed else 1


if __name__ == "__main__":
    raise SystemExit(main())
