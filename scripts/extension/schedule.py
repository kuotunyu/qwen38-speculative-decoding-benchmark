import random


def build_epoch_schedule(
    prompts_by_task: dict[str, list[dict]], epoch: int, seed: int
) -> list[tuple[str, dict]]:
    items = [
        (task, prompt)
        for task, prompts in prompts_by_task.items()
        for prompt in prompts
    ]
    random.Random(f"{seed}:{epoch}").shuffle(items)
    return items
