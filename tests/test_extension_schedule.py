from scripts.extension.schedule import build_epoch_schedule


def test_epoch_schedule_contains_each_prompt_once_and_is_deterministic():
    prompts = {"code": [{"id": "c1"}, {"id": "c2"}], "json": [{"id": "j1"}]}
    first = build_epoch_schedule(prompts, epoch=1, seed=20260823)
    second = build_epoch_schedule(prompts, epoch=1, seed=20260823)
    assert first == second
    assert sorted((task, prompt["id"]) for task, prompt in first) == [
        ("code", "c1"), ("code", "c2"), ("json", "j1")]


def test_different_epochs_use_different_prompt_order():
    prompts = {"code": [{"id": f"c{i}"} for i in range(8)]}
    assert build_epoch_schedule(prompts, 0, 20260823) != build_epoch_schedule(prompts, 1, 20260823)
