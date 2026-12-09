from pathlib import Path

import numpy as np

from wm4vla.scripts.eval_cosmos_k6_tree import (
    EvaluationError,
    aggregate,
    atomic_write_json,
    compute_psnr,
    compute_ssim,
    parse_args,
    select_eval_windows,
    shard_windows,
    summarize_records,
)


def test_metrics_are_exact_for_identical_images():
    image = np.arange(12 * 12 * 3, dtype=np.uint8).reshape(12, 12, 3)
    assert compute_psnr(image, image) == float("inf")
    assert compute_ssim(image, image) == 1.0


def test_infinite_psnr_has_a_strict_json_representation(tmp_path):
    records = [
        {"delay": delay, "psnr_db": "inf", "ssim": 1.0}
        for delay in range(1, 7)
    ]
    summary = summarize_records(records)
    assert summary["d=1"]["psnr_db"] == "inf"
    assert summary["d=1"]["psnr_sem"] is None
    output = tmp_path / "metrics.json"
    atomic_write_json(output, {"summary": summary, "records": records})
    assert '"inf"' in output.read_text()


def test_window_selection_is_episode_balanced_and_deterministic():
    windows = [
        (Path("a.parquet"), 1, start) for start in range(8)
    ] + [
        (Path("b.parquet"), 2, start) for start in range(3)
    ]
    first = select_eval_windows(windows, samples_per_episode=2, seed=42)
    second = select_eval_windows(windows, samples_per_episode=2, seed=42)
    assert first == second
    assert len(first) == 4
    assert [row[2] for row in first].count(1) == 2
    assert [row[2] for row in first].count(2) == 2


def test_shards_partition_selected_windows_without_overlap():
    selected = [(i, Path("a.parquet"), 1, i) for i in range(11)]
    shards = [
        shard_windows(selected, num_shards=4, shard_index=index)
        for index in range(4)
    ]
    flattened = [row for shard in shards for row in shard]
    assert sorted(flattened) == selected
    assert len(set(flattened)) == len(selected)


def test_summary_reports_per_delay_means_and_sample_sem():
    records = []
    for delay in range(1, 7):
        records.extend(
            [
                {"delay": delay, "psnr_db": 20.0 + delay, "ssim": 0.8},
                {"delay": delay, "psnr_db": 22.0 + delay, "ssim": 1.0},
            ]
        )
    summary = summarize_records(records)
    assert summary["d=1"]["n"] == 2
    assert summary["d=1"]["psnr_db"] == 22.0
    assert summary["d=1"]["psnr_sem"] == 1.0
    assert np.isclose(summary["d=6"]["ssim"], 0.9)


def test_run_paths_can_be_supplied_by_environment(monkeypatch):
    monkeypatch.setenv("METAWORLD_DATA_ROOT", "/data/metaworld")
    monkeypatch.setenv("METAWORLD_T5_EMB_PATH", "/data/t5.pkl")
    monkeypatch.setenv("LIGHTVAE_PTH", "/models/lightvae.safetensors")
    monkeypatch.setenv("LIGHTX2V_ROOT", "/opt/LightX2V")
    args = parse_args(["run", "--ckpt", "/models/model.pt", "--output", "/tmp/out.json"])
    assert args.data_root == Path("/data/metaworld")
    assert args.t5_emb_path == Path("/data/t5.pkl")
    assert args.tokenizer_vae_pth == Path("/models/lightvae.safetensors")
    assert args.lightx2v_root == Path("/opt/LightX2V")


def test_aggregate_rejects_smoke_capped_shards(tmp_path):
    shard = tmp_path / "shard.json"
    shard.write_text(
        """{
          "contract": "cosmos-predict2p5-k6-tree-psnr-ssim-v1",
          "complete": true,
          "meta": {
            "checkpoint_sha256": "abc",
            "data_root": "/data",
            "t5_emb_path": "/t5",
            "tokenizer_vae_pth": "/vae",
            "experiment": "exp",
            "sample_seed": 42,
            "sampler_seed": 42,
            "samples_per_episode": 1,
            "num_steps": 35,
            "num_shards": 1,
            "max_windows": 1,
            "shard_index": 0
          },
          "records": []
        }"""
    )
    args = parse_args(
        ["aggregate", "--inputs", str(shard), "--output", str(tmp_path / "result.json")]
    )
    try:
        aggregate(args)
    except EvaluationError as error:
        assert "smoke tests" in str(error)
    else:
        raise AssertionError("smoke-capped shards must not be aggregated")
