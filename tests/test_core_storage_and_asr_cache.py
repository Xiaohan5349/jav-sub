"""Tests for SQLite ASR chunk cache, storage scanner/cleaner safety, and unused model cleanup."""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest

import bootstrap
import core.storage as storage_mod
from asr.cache import ASR_CACHE_DB_NAME, ASR_CACHE_SCHEMA, AsrChunkCache, compute_asr_signature
from core.model_updater import ASR_MANIFEST_FILENAME, write_active_asr_manifest
from core.paths import WorkspaceInstanceLock, WorkspacePaths, is_safe_workspace_path
from core.settings import SettingsManager
from core.storage import build_storage_protection, clean_storage, scan_storage
from llm.cache import LLM_CACHE_SCHEMA
from pipeline.publisher import GENERATION_MANIFEST_SCHEMA


def _make_junction(link_path: Path, target_path: Path) -> None:
    if os.name == "nt":
        subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link_path), str(target_path)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    else:
        link_path.symlink_to(target_path, target_is_directory=True)


def _create_official_output_archive(root: Path, job_id: str, *, extra_file: str | None = None) -> Path:
    archive = root / job_id
    gen_dir = archive / "generations" / "gen-run1"
    gen_dir.mkdir(parents=True, exist_ok=True)
    srt_name = "sample-a.srt"
    (gen_dir / srt_name).write_text("1\n00:00:00,000 --> 00:00:01,000\nhi\n", encoding="utf-8")
    manifest = {
        "schema": GENERATION_MANIFEST_SCHEMA,
        "job_id": job_id,
        "run_id": "run1",
        "srt_filename": srt_name,
        "bilingual_filename": "sample-a.bilingual.json",
        "cue_count": 1,
        "files": {srt_name: "0" * 64},
    }
    (gen_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (archive / "latest.json").write_text(
        json.dumps({"generation": "gen-run1", "manifest": manifest}),
        encoding="utf-8",
    )
    if extra_file:
        (gen_dir / extra_file).write_text("user edited subtitle", encoding="utf-8")
    return archive


def _create_hf_hub_revision(
    hub_dir: Path,
    repo_id: str,
    commit_hash: str,
    files: dict[str, bytes],
    *,
    ref_name: str | None = "main",
) -> tuple[Path, dict[str, Path]]:
    repo_dir = hub_dir / f"models--{repo_id.replace('/', '--')}"
    snap_dir = repo_dir / "snapshots" / commit_hash
    blobs_dir = repo_dir / "blobs"
    refs_dir = repo_dir / "refs"
    snap_dir.mkdir(parents=True, exist_ok=True)
    blobs_dir.mkdir(parents=True, exist_ok=True)
    refs_dir.mkdir(parents=True, exist_ok=True)

    created_files: dict[str, Path] = {}
    for fname, raw in files.items():
        fpath = snap_dir / fname
        fpath.parent.mkdir(parents=True, exist_ok=True)
        fpath.write_bytes(raw)
        created_files[fname] = fpath
    if ref_name:
        (refs_dir / ref_name).write_text(commit_hash, encoding="utf-8")
    return (repo_dir, created_files)


def test_sqlite_asr_cache_pragmas_vacuum_validation_and_corruption(tmp_path: Path) -> None:
    ws = WorkspacePaths(tmp_path / "asr_cache_ws")
    ws.ensure_runtime_dirs()
    snap = SettingsManager(ws).current()
    sig = compute_asr_signature(snap)
    assert len(sig) == 24

    sha_v3 = "a" * 64
    sha_silent = "e" * 64
    with AsrChunkCache(ws.asr_cache_dir) as cache:
        assert cache.put(sig, sha_v3, [{"start": 0.0, "end": 1.5, "speaker": "S01", "text": "おはよう"}])
        assert cache.get(sig, sha_v3) == [{"start": 0.0, "end": 1.5, "speaker": "S01", "text": "おはよう"}]
        # Real silence `[]` is preserved as a valid cache hit.
        assert cache.put(sig, sha_silent, [])
        assert cache.get(sig, sha_silent) == []
        # `[null]` is rejected as malformed (NOT coerced into silence `[]`).
        assert cache.put(sig, "f" * 64, [None]) is False  # type: ignore[list-item]

    # Verify auto_vacuum=INCREMENTAL (2) and strict validation of malformed rows injected into SQLite.
    db_path = ws.asr_cache_dir / ASR_CACHE_DB_NAME
    assert db_path.is_file()
    conn = sqlite3.connect(str(db_path))
    try:
        assert conn.execute("PRAGMA auto_vacuum").fetchone()[0] == 2
        assert str(conn.execute("PRAGMA journal_mode").fetchone()[0]).lower() == "wal"
        malformed_payloads = [
            ("bad_null", b"[null]"),
            ("bad_str_ts", b'[{"start":"bad","end":1.0,"text":"x"}]'),
            ("bad_nan", b'[{"start":NaN,"end":1.0,"text":"x"}]'),
            ("bad_inf", b'[{"start":0.0,"end":Infinity,"text":"x"}]'),
            ("bad_order", b'[{"start":2.0,"end":1.0,"text":"x"}]'),
            ("bad_bool", b'[{"start":true,"end":2.0,"text":"x"}]'),
            ("bad_overflow", f'[{{"start":{10**400},"end":{10**400},"text":"x"}}]'.encode("ascii")),
        ]
        for key, raw_blob in malformed_payloads:
            conn.execute(
                "INSERT OR REPLACE INTO asr_chunks VALUES (?, ?, 3, ?, ?, 100, 100)",
                (sig, key, sqlite3.Binary(raw_blob), len(raw_blob)),
            )
        conn.commit()
    finally:
        conn.close()

    with AsrChunkCache(ws.asr_cache_dir) as cache:
        for key in ("bad_null", "bad_str_ts", "bad_nan", "bad_inf", "bad_order", "bad_bool", "bad_overflow"):
            assert cache.get(sig, key) is None
        # Real silence stored in SQLite still returns `[]`.
        assert cache.get(sig, sha_silent) == []

    # Verify LRU eviction actually reclaims SQLite freelist pages via incremental_vacuum().fetchall() and shrinks file.
    vac_ws = WorkspacePaths(tmp_path / "asr_vacuum_ws")
    vac_ws.ensure_runtime_dirs()
    vac_db = vac_ws.asr_cache_dir / ASR_CACHE_DB_NAME
    big_text = "あ" * 2500
    with AsrChunkCache(vac_ws.asr_cache_dir, max_entries=120, max_bytes=10 * 1024 * 1024) as cache:
        for i in range(120):
            assert cache.put(sig, f"{i:064x}", [{"start": 0.0, "end": 2.0, "speaker": "S01", "text": big_text}])
    size_before = vac_db.stat().st_size

    with AsrChunkCache(vac_ws.asr_cache_dir, max_entries=20, max_bytes=10 * 1024 * 1024) as cache:
        assert cache.put(sig, f"{999:064x}", [{"start": 0.0, "end": 2.0, "speaker": "S01", "text": big_text}])
        assert cache._conn is not None
        for i in range(120):
            cache._conn.execute(
                "UPDATE asr_chunks SET last_accessed_at = ? WHERE signature = ? AND pcm_sha256 = ?",
                (1000 + i, sig, f"{i:064x}"),
            )
        cache._conn.commit()

    conn = sqlite3.connect(str(vac_db))
    try:
        rem_count = int(conn.execute("SELECT COUNT(*) FROM asr_chunks").fetchone()[0])
        freelist_after = int(conn.execute("PRAGMA freelist_count").fetchone()[0])
        assert rem_count <= 16  # 80% of max_entries=20
        assert freelist_after == 0
    finally:
        conn.close()
    assert vac_db.stat().st_size < size_before

    # Corrupt DB degrades gracefully without crashing ASR and releases file handle so Windows can unlink it.
    db_path.write_bytes(b"not-a-valid-sqlite-database-header!!!")
    with AsrChunkCache(ws.asr_cache_dir) as cache:
        assert cache.get(sig, sha_v3) is None
        assert cache.put(sig, "d" * 64, [{"start": 0.0, "end": 0.5, "speaker": "S01", "text": "x"}]) is False
        db_path.unlink()
    assert not db_path.exists()

    # Storage cleanup covers all retired LLM ceiling files under legacy_asr_cache.
    legacy_ceil = ws.llm_cache_dir / "max_output_tokens.json"
    retired_ceil = ws.llm_cache_dir / "max_tokens.json"
    legacy_ceil.write_text(json.dumps({"k1": 4096}), encoding="utf-8")
    retired_ceil.write_text(json.dumps({"k2": 8192}), encoding="utf-8")
    prot = build_storage_protection(ws, snap)
    scan_ceil = {c["id"]: c for c in scan_storage(ws, snap, prot)["categories"]}
    assert scan_ceil["legacy_asr_cache"]["files"] >= 2
    assert scan_ceil["llm_cache"]["files"] == 0
    clean_storage(ws, snap, prot, categories=["legacy_asr_cache"])
    assert not legacy_ceil.exists()
    assert not retired_ceil.exists()


def test_ancestor_junction_blocks_storage_cleanup(tmp_path: Path) -> None:
    # 1. Ancestor Junction inside workspace: `cache/` -> `models/`
    ws = WorkspacePaths(tmp_path / "anc_junc_ws")
    ws.root.mkdir(parents=True)
    ws.models_dir.mkdir(parents=True)
    protected_model_dir = ws.models_dir / "llm" / "ab"
    protected_model_dir.mkdir(parents=True)
    precious_gguf = protected_model_dir / ("a" * 32 + ".json")
    precious_gguf.write_text(json.dumps({"schema": LLM_CACHE_SCHEMA, "items": {"1": "hi"}}), encoding="utf-8")

    # Also place an ASR v3 JSON inside `models/asr/` so junctioned `cache/asr` sees it.
    sig = "a" * 24
    sha = "1" * 64
    model_asr_json = ws.models_dir / "asr" / sig / sha[:2] / f"{sha}.json"
    model_asr_json.parent.mkdir(parents=True)
    model_asr_json.write_text(
        json.dumps({"schema": ASR_CACHE_SCHEMA, "segments": [{"start": 0.0, "end": 1.0, "text": "ok"}]}),
        encoding="utf-8",
    )

    _make_junction(ws.cache_dir, ws.models_dir)
    assert is_safe_workspace_path(
        ws.llm_cache_dir / "ab" / ("a" * 32 + ".json"),
        allowed_root=ws.llm_cache_dir,
        workspace_root=ws.root,
    ) is False

    snap = SettingsManager(ws).current()
    prot = build_storage_protection(ws, snap)
    summary = scan_storage(ws, snap, prot)
    by_id = {c["id"]: c for c in summary["categories"]}
    assert by_id["llm_cache"]["files"] == 0
    assert by_id["asr_cache"]["files"] == 0

    clean_storage(ws, snap, prot, categories=["llm_cache", "asr_cache", "temp_and_uv"])
    assert precious_gguf.is_file()
    assert model_asr_json.is_file()

    # 2. Ancestor Junction pointing outside workspace (`logs/` -> external folder)
    ws_ext = WorkspacePaths(tmp_path / "ext_junc_ws")
    ws_ext.root.mkdir(parents=True)
    ext_dir = tmp_path / "outside_logs"
    ext_dir.mkdir()
    old_ext_log = ext_dir / "keep.log"
    old_ext_log.write_text("outside", encoding="utf-8")
    old_t = time.time() - 20 * 86400
    os.utime(old_ext_log, (old_t, old_t))
    _make_junction(ws_ext.logs_dir, ext_dir)

    snap_ext = SettingsManager(ws_ext).current()
    prot_ext = build_storage_protection(ws_ext, snap_ext)
    sum_ext = scan_storage(ws_ext, snap_ext, prot_ext)
    assert {c["id"]: c for c in sum_ext["categories"]}["old_logs"]["files"] == 0
    clean_storage(ws_ext, snap_ext, prot_ext, categories=["old_logs"])
    assert old_ext_log.is_file()


def test_storage_unknown_user_files_and_manifest_ownership_protection(tmp_path: Path) -> None:
    ws = WorkspacePaths(tmp_path / "strict_ownership_ws")
    ws.ensure_runtime_dirs()
    snap = SettingsManager(ws).current()
    now = time.time()

    # 1. Logs: old `.log` cleaned, old `sample-a.srt` & recent `.log` preserved!
    old_log = ws.job_logs_dir / "old.run.log"
    stranger_srt = ws.logs_dir / "sample-a.srt"
    new_log = ws.job_logs_dir / "new.run.log"
    old_log.write_text("old-log" * 20, encoding="utf-8")
    stranger_srt.write_text("1\n00:00:00,000 --> 00:00:01,000\nkeep\n", encoding="utf-8")
    new_log.write_text("recent", encoding="utf-8")
    os.utime(old_log, (now - 10 * 86400, now - 10 * 86400))
    os.utime(stranger_srt, (now - 10 * 86400, now - 10 * 86400))
    os.utime(new_log, (now - 3600, now - 3600))

    # 2. Legacy 12-hex ASR: empty `{}` or foreign `{"schema":"unrelated_v1"}` rejected;
    # valid v1.0.x signature cleans only known hash JSONs and keeps stranger `.txt`!
    fake12 = ws.asr_cache_dir / "111111111111"
    fake12.mkdir(parents=True)
    (fake12 / "signature.json").write_text("{}", encoding="utf-8")
    (fake12 / "notes.txt").write_text("stranger", encoding="utf-8")

    unrelated12 = ws.asr_cache_dir / "222222222222"
    unrelated12.mkdir(parents=True)
    (unrelated12 / "signature.json").write_text('{"schema":"unrelated_v1"}', encoding="utf-8")
    (unrelated12 / ("2" * 64 + ".json")).write_text('{"schema":"unrelated_v1"}', encoding="utf-8")

    real12 = ws.asr_cache_dir / "4a4dcc17177d"
    real12.mkdir(parents=True)
    (real12 / "signature.json").write_text(
        '{"schema":"asr_result_cache_v1","stage":"text","backend":"qwen"}',
        encoding="utf-8",
    )
    (real12 / ("1" * 64 + ".json")).write_text('{"schema":"asr_result_cache_v1"}', encoding="utf-8")
    (real12 / "keep_me.txt").write_text("user file inside legacy dir", encoding="utf-8")

    legacy_v2 = ws.asr_cache_dir / ("2" * 24) / "aa"
    legacy_v2.mkdir(parents=True)
    (legacy_v2 / ("a" * 64 + ".json")).write_text('{"schema":"moss_asr_chunk_v2","segments":[]}', encoding="utf-8")
    (legacy_v2 / "stranger.txt").write_text("keep", encoding="utf-8")

    # 3. LLM cache: valid 32-hex schema JSON cleaned; `cache/llm/sample-b.srt` & malformed list schema preserved without TypeError!
    llm_bucket = ws.llm_cache_dir / "ab"
    llm_bucket.mkdir(parents=True)
    valid_llm = llm_bucket / ("a" * 32 + ".json")
    valid_llm.write_text(json.dumps({"schema": LLM_CACHE_SCHEMA, "items": {"1": "你好"}}), encoding="utf-8")
    stranger_llm_srt = ws.llm_cache_dir / "sample-b.srt"
    stranger_llm_srt.write_text("keep srt", encoding="utf-8")
    stranger_llm_json = llm_bucket / ("b" * 32 + ".json")
    stranger_llm_json.write_text('{"schema": [], "other": 1}', encoding="utf-8")

    # 4. Outputs: exact manifest match cleaned; archive with extra `sample-a-edited.srt` & malformed list-schema manifest preserved!
    cleanable_out = _create_official_output_archive(ws.outputs_dir, "done_job")
    edited_out = _create_official_output_archive(ws.outputs_dir, "edited_job", extra_file="sample-a-edited.srt")
    paused_out = _create_official_output_archive(ws.outputs_dir, "paused_retry_job")
    malformed_out = ws.outputs_dir / "malformed_schema_job" / "generations" / "gen-bad"
    malformed_out.mkdir(parents=True)
    (malformed_out / "manifest.json").write_text('{"schema": [], "files": {}}', encoding="utf-8")

    # 5. External junction inside tmp/chunks + pending-update.json protection.
    ext_dir = tmp_path / "external_victim"
    ext_dir.mkdir()
    victim = ext_dir / "important.txt"
    victim.write_text("precious", encoding="utf-8")
    ws.chunks_tmp_dir.mkdir(parents=True, exist_ok=True)
    _make_junction(ws.chunks_tmp_dir / "escape", ext_dir)
    (ws.chunks_tmp_dir / "chunk_0001.wav").write_bytes(b"1" * 1024)
    ws.updates_tmp_dir.mkdir(parents=True, exist_ok=True)
    (ws.updates_tmp_dir / "pending-update.json").write_text('{"version":"1.2.0"}', encoding="utf-8")
    (ws.updates_tmp_dir / "staged.zip").write_bytes(b"2" * 1024)

    prot = build_storage_protection(
        ws,
        snap,
        protected_output_dirs={"paused_retry_job"},
    )
    summary = scan_storage(ws, snap, prot, now=now)
    by_id = {c["id"]: c for c in summary["categories"]}

    assert by_id["old_logs"]["files"] == 1
    assert by_id["legacy_asr_cache"]["files"] == 3  # real12 signature + hash json + legacy_v2 hash json
    assert by_id["llm_cache"]["files"] == 1
    assert by_id["outputs"]["files"] == 3  # ONLY cleanable_out (latest.json + manifest.json + sample-a.srt)

    clean_storage(
        ws,
        snap,
        prot,
        categories=["old_logs", "legacy_asr_cache", "llm_cache", "outputs", "temp_and_uv"],
        now=now,
    )

    assert not old_log.exists()
    assert stranger_srt.is_file()
    assert new_log.is_file()
    assert (fake12 / "notes.txt").is_file()
    assert (fake12 / "signature.json").is_file()
    assert (unrelated12 / "signature.json").is_file()
    assert (unrelated12 / ("2" * 64 + ".json")).is_file()
    assert not (real12 / "signature.json").exists()
    assert not (real12 / ("1" * 64 + ".json")).exists()
    assert (real12 / "keep_me.txt").is_file()
    assert not (legacy_v2 / ("a" * 64 + ".json")).exists()
    assert (legacy_v2 / "stranger.txt").is_file()
    assert not valid_llm.exists()
    assert stranger_llm_srt.is_file()
    assert stranger_llm_json.is_file()
    assert not cleanable_out.exists()
    assert (edited_out / "generations" / "gen-run1" / "sample-a-edited.srt").is_file()
    assert (paused_out / "latest.json").is_file()
    assert (malformed_out / "manifest.json").is_file()
    assert victim.is_file()
    assert (ws.updates_tmp_dir / "staged.zip").is_file()

    # TOCTOU check: adding an edited SRT to a planned output_archive before execution aborts deletion of that archive.
    toctou_out = _create_official_output_archive(ws.outputs_dir, "toctou_job")
    plans = storage_mod._build_category_plans(ws, prot)
    assert len(plans["outputs"].rules) == 1
    added_srt = toctou_out / "generations" / "gen-run1" / "sample-a-edited.srt"
    added_srt.write_text("added mid-cleanup", encoding="utf-8")
    b, c, s = storage_mod._evaluate_plan(plans["outputs"], paths=ws, cutoff_ts=now, execute=True)
    assert b == 0 and c == 0 and s == 1
    assert added_srt.is_file()
    assert (toctou_out / "latest.json").is_file()


def test_unused_model_exact_whitelist_config_error_and_fail_closed(tmp_path: Path) -> None:
    ws = WorkspacePaths(tmp_path / "model_clean_ws")
    ws.ensure_runtime_dirs()
    snap = SettingsManager(ws).current()

    # Active ASR spans rev-b model + reused rev-a mmproj; rev-a also has a stranger notes.txt; plus non-rev dir.
    rev_a = ws.models_dir / "asr-managed" / "aaaa1111"
    rev_b = ws.models_dir / "asr-managed" / "bbbb2222"
    rev_old = ws.models_dir / "asr-managed" / "cccc3333"
    stranger_managed_dir = ws.models_dir / "asr-managed" / "my-custom-notes"
    for d in (rev_a, rev_b, rev_old, stranger_managed_dir):
        d.mkdir(parents=True)
    stale_model_a = rev_a / "MOSS-Transcribe-Diarize-JA-NSFW-BF16.gguf"
    active_mmproj_a = rev_a / "mmproj-MOSS-Transcribe-Diarize-JA-NSFW-BF16.gguf"
    stranger_in_rev_a = rev_a / "readme.txt"
    active_model_b = rev_b / "MOSS-Transcribe-Diarize-JA-NSFW-BF16.gguf"
    ancient_model = rev_old / "MOSS-Transcribe-Diarize-JA-NSFW-BF16.gguf"
    stranger_managed_file = stranger_managed_dir / "custom.gguf"
    stale_model_a.write_bytes(b"A" * 4096)
    active_mmproj_a.write_bytes(b"M" * 2048)
    stranger_in_rev_a.write_text("keep me", encoding="utf-8")
    active_model_b.write_bytes(b"B" * 4096)
    ancient_model.write_bytes(b"C" * 3072)
    stranger_managed_file.write_bytes(b"Z" * 2048)

    write_active_asr_manifest(
        ws,
        repo="jaykwok/MOSS-Transcribe-Diarize-JA-NSFW-GGUF",
        revision="bbbb2222",
        model_file=active_model_b.name,
        mmproj_file=active_mmproj_a.name,
        model_path=active_model_b,
        mmproj_path=active_mmproj_a,
        model_sha256="1" * 64,
        mmproj_sha256="2" * 64,
        installed_via="hf_manual",
    )

    # Seed HF Hub: official retired Qwen3-ASR, active+obsolete Hy-MT3, and non-official SakuraLLM/sample-a (MUST BE PROTECTED!).
    hub_dir = ws.models_dir / "hub"
    qwen_repo, _ = _create_hf_hub_revision(
        hub_dir,
        "jaykwok/Qwen3-ASR-1.7B-JA-Anime-Galgame-hf",
        "1111111111111111111111111111111111111111",
        {"model.safetensors": b"Q" * 5000},
    )
    hymt_repo, hymt_active_files = _create_hf_hub_revision(
        hub_dir,
        "tencent/Hy-MT3-7B-GGUF",
        "2222222222222222222222222222222222222222",
        {"Hy-MT3-7B-Q4_K_M.gguf": b"H" * 6000},
        ref_name="main",
    )
    _create_hf_hub_revision(
        hub_dir,
        "tencent/Hy-MT3-7B-GGUF",
        "3333333333333333333333333333333333333333",
        {"Hy-MT3-7B-Q4_K_M.gguf": b"O" * 5500},
        ref_name=None,
    )
    sakura_stranger_repo, _ = _create_hf_hub_revision(
        hub_dir,
        "SakuraLLM/sample-a",
        "4444444444444444444444444444444444444444",
        {"weights.gguf": b"U" * 7000},
    )

    # Flat dirs: exact official retired Qwen + superseded MOSS flat copy + non-official SakuraLLM flat dir
    # + official retired flat names polluted with stranger files or lacking real weight files (MUST BE PROTECTED!).
    flat_qwen = ws.models_dir / "jaykwok-Qwen3-ASR-1.7B-JA-Anime-Galgame-hf"
    flat_qwen.mkdir(parents=True)
    (flat_qwen / "weights.bin").write_bytes(b"F" * 3000)

    flat_qwen_stranger = ws.models_dir / "jaykwok-Qwen3-ASR-0.6B-JA-Anime-Galgame-hf"
    flat_qwen_stranger.mkdir(parents=True)
    (flat_qwen_stranger / "model.safetensors").write_bytes(b"W" * 1000)
    (flat_qwen_stranger / "sample-a.srt").write_text("user subtitle", encoding="utf-8")

    flat_hymt_empty_weights = ws.models_dir / "tencent-Hy-MT2-7B-GGUF"
    flat_hymt_empty_weights.mkdir(parents=True)
    (flat_hymt_empty_weights / "notes.txt").write_text("no weights here", encoding="utf-8")

    # Official HF retired repo containing an extra non-HF `notes/sample-b.srt` (MUST BE PROTECTED!).
    hymt15_polluted_repo, _ = _create_hf_hub_revision(
        hub_dir,
        "tencent/Hy-MT1.5-7B-GGUF",
        "5555555555555555555555555555555555555555",
        {"model.gguf": b"1" * 1000},
    )
    (hymt15_polluted_repo / "notes").mkdir(parents=True)
    (hymt15_polluted_repo / "notes" / "sample-b.srt").write_text("user note", encoding="utf-8")

    flat_moss = ws.models_dir / "jaykwok-MOSS-Transcribe-Diarize-JA-NSFW-GGUF"
    flat_moss.mkdir(parents=True)
    (flat_moss / active_model_b.name).write_bytes(b"X" * 3000)

    flat_sakura = ws.models_dir / "SakuraLLM-sample-a"
    flat_sakura.mkdir(parents=True)
    (flat_sakura / "custom.gguf").write_bytes(b"S" * 3000)

    ws.runtime_llama_dir.mkdir(parents=True)
    (ws.runtime_llama_dir / "llama-server.exe").write_bytes(b"R" * 1024)

    # Config error must fail-closed and disable model cleanup immediately.
    prot_cfg_err = build_storage_protection(ws, snap, config_error="invalid json")
    assert prot_cfg_err.model_protection_ok is False
    sum_cfg_err = scan_storage(ws, snap, prot_cfg_err)
    assert sum_cfg_err["obsolete_models"] == []
    assert "配置文件" in sum_cfg_err["model_cleanup_disabled_reason"]

    prot = build_storage_protection(ws, snap)
    assert prot.model_protection_ok is True
    summary = scan_storage(ws, snap, prot)
    obs_by_id = {m["id"]: m for m in summary["obsolete_models"]}

    assert f"asr-managed:aaaa1111/{stale_model_a.name}" in obs_by_id
    assert "asr-managed:cccc3333" in obs_by_id
    assert "asr-managed:bbbb2222" not in obs_by_id
    assert f"asr-managed:aaaa1111/{active_mmproj_a.name}" not in obs_by_id
    assert not any("my-custom-notes" in k or "readme.txt" in k for k in obs_by_id)
    assert "hub:jaykwok/Qwen3-ASR-1.7B-JA-Anime-Galgame-hf:1111111111111111111111111111111111111111" in obs_by_id
    assert "hub:tencent/Hy-MT3-7B-GGUF:3333333333333333333333333333333333333333" in obs_by_id
    assert "hub:tencent/Hy-MT3-7B-GGUF:2222222222222222222222222222222222222222" not in obs_by_id
    # Config-driven `models/hub/` scan: unconfigured standard HF repos are opt-in cleanable,
    # while flat dirs under `models/`, custom `asr-managed/` dirs, and polluted HF repos stay protected.
    assert "hub:SakuraLLM/sample-a:4444444444444444444444444444444444444444" in obs_by_id
    assert "flat:jaykwok-Qwen3-ASR-1.7B-JA-Anime-Galgame-hf" in obs_by_id
    assert "flat:jaykwok-MOSS-Transcribe-Diarize-JA-NSFW-GGUF" in obs_by_id
    assert "flat:jaykwok-Qwen3-ASR-0.6B-JA-Anime-Galgame-hf" not in obs_by_id
    assert "flat:tencent-Hy-MT2-7B-GGUF" not in obs_by_id
    assert not any("Hy-MT1.5" in k for k in obs_by_id)

    res = clean_storage(ws, snap, prot, categories=[], model_item_ids=list(obs_by_id.keys()))
    assert res["error"] == ""
    assert res["freed_bytes"] > 0
    assert not stale_model_a.exists()
    assert not rev_old.exists()
    assert active_mmproj_a.is_file()
    assert active_model_b.is_file()
    assert stranger_in_rev_a.is_file()
    assert stranger_managed_file.is_file()
    assert not qwen_repo.exists()
    assert hymt_active_files["Hy-MT3-7B-Q4_K_M.gguf"].is_file()
    assert not (hymt_repo / "snapshots" / "3333333333333333333333333333333333333333").exists()
    assert not sakura_stranger_repo.exists()
    assert flat_sakura.is_dir()
    assert (flat_qwen_stranger / "sample-a.srt").is_file()
    assert (flat_hymt_empty_weights / "notes.txt").is_file()
    assert (hymt15_polluted_repo / "notes" / "sample-b.srt").is_file()
    assert not flat_qwen.exists()
    assert not flat_moss.exists()
    assert (ws.runtime_llama_dir / "llama-server.exe").is_file()

    # Corrupt active ASR manifest also fails closed.
    (ws.models_dir / ASR_MANIFEST_FILENAME).write_text("{corrupt-json", encoding="utf-8")
    prot_bad = build_storage_protection(ws, snap)
    assert prot_bad.model_protection_ok is False
    assert scan_storage(ws, snap, prot_bad)["obsolete_models"] == []


def test_uv_cleanup_missing_failure_timeout_and_success(tmp_path: Path, monkeypatch: Any) -> None:
    ws = WorkspacePaths(tmp_path / "uv_clean_ws")
    ws.ensure_runtime_dirs()
    snap = SettingsManager(ws).current()
    prot = build_storage_protection(ws, snap)

    wheel = ws.uv_cache_dir / "archive-v0" / "pkg.whl"
    wheel.parent.mkdir(parents=True)
    wheel.write_bytes(b"w" * 4096)

    # 1. Missing uv binary -> skips cache/uv without force-deleting it.
    monkeypatch.setattr(storage_mod, "_find_local_uv", lambda _p: None)
    r_missing = clean_storage(ws, snap, prot, categories=["temp_and_uv"])
    assert wheel.is_file()
    assert r_missing["skipped_files"] >= 1
    assert r_missing["freed_bytes"] == 0

    # 2. Non-zero exit code -> skips cache/uv without force-deleting it.
    fake_uv = ws.root / ("uv.exe" if os.name == "nt" else "uv")
    fake_uv.write_bytes(b"fake")
    monkeypatch.setattr(storage_mod, "_find_local_uv", lambda _p: fake_uv)

    class _Fail:
        returncode = 2

    monkeypatch.setattr(storage_mod.subprocess, "run", lambda *_a, **_kw: _Fail())
    r_fail = clean_storage(ws, snap, prot, categories=["temp_and_uv"])
    assert wheel.is_file()
    assert r_fail["skipped_files"] >= 1

    # 3. Timeout -> skips cache/uv without force-deleting it.
    def _timeout(*_a: Any, **_kw: Any) -> Any:
        raise subprocess.TimeoutExpired(cmd="uv", timeout=60)

    monkeypatch.setattr(storage_mod.subprocess, "run", _timeout)
    r_to = clean_storage(ws, snap, prot, categories=["temp_and_uv"])
    assert wheel.is_file()
    assert r_to["skipped_files"] >= 1

    # 4. Real success (rc=0) keeps uv's `.lock` file intact, reports freed bytes, and subsequent scan shows 0 files!
    def _ok_uv_clean(cmd: list[str], **_kw: Any) -> Any:
        assert "cache" in cmd and "clean" in cmd
        shutil.rmtree(ws.uv_cache_dir / "archive-v0", ignore_errors=True)
        (ws.uv_cache_dir / ".lock").write_bytes(b"")

        class _Ok:
            returncode = 0

        return _Ok()

    monkeypatch.setattr(storage_mod.subprocess, "run", _ok_uv_clean)
    r_ok = clean_storage(ws, snap, prot, categories=["temp_and_uv"])
    assert not wheel.exists()
    assert (ws.uv_cache_dir / ".lock").is_file()
    assert r_ok["freed_bytes"] == 4096
    assert r_ok["skipped_files"] == 0
    post_sum = scan_storage(ws, snap, prot)
    assert {c["id"]: c for c in post_sum["categories"]}["temp_and_uv"]["files"] == 0


def test_workspace_exclusive_maintenance_blocks_peer_and_bootstrap_no_cache(
    tmp_path: Path, monkeypatch: Any
) -> None:
    ws = WorkspacePaths(tmp_path / "lock_ws")
    ws.ensure_runtime_dirs()
    lock_a = WorkspaceInstanceLock(ws)
    lock_b = WorkspaceInstanceLock(ws)
    lock_a.acquire()
    try:
        lock_b.acquire()
        try:
            with pytest.raises(RuntimeError, match="其他正在运行"):
                with lock_a.exclusive_maintenance(timeout_s=0.3):
                    pass
        finally:
            lock_b.release(sweep_tmp=False)
        with lock_a.exclusive_maintenance(timeout_s=0.5):
            assert True
    finally:
        lock_a.release(sweep_tmp=False)

    seen_cmds: list[list[str]] = []
    monkeypatch.setattr(bootstrap, "find_or_bootstrap_uv", lambda *_a, **_kw: Path("uv.exe"))
    monkeypatch.setattr(bootstrap, "verify_venv_imports", lambda *_a, **_kw: (True, ""))

    class _Ok:
        returncode = 0

    def _fake_run(cmd: list[str], **_kw: Any) -> _Ok:
        seen_cmds.append(list(cmd))
        return _Ok()

    monkeypatch.setattr(bootstrap.subprocess, "run", _fake_run)

    pkg_dir = tmp_path / "pkg_install"
    (pkg_dir / ".venv").mkdir(parents=True)
    bootstrap.sync_environment(pkg_dir, yes=True)
    assert "--no-cache" in seen_cmds[-1]

    dev_dir = tmp_path / "dev_checkout"
    (dev_dir / ".git").mkdir(parents=True)
    (dev_dir / ".venv").mkdir(parents=True)
    bootstrap.sync_environment(dev_dir, yes=True)
    assert "--no-cache" not in seen_cmds[-1]


def test_storage_config_driven_custom_moss_and_same_repo_quant_cleanup(tmp_path: Path) -> None:
    ws = WorkspacePaths(tmp_path / "ws")
    ws.ensure_runtime_dirs()
    settings = SettingsManager(ws)

    # 1. Seed bundled MOSS in `models/asr-managed/`.
    rev_bundled = ws.models_dir / "asr-managed" / "aaaa1111bbbb"
    rev_bundled.mkdir(parents=True)
    bundled_m = rev_bundled / "MOSS-Transcribe-Diarize-JA-NSFW-BF16.gguf"
    bundled_p = rev_bundled / "mmproj-MOSS-Transcribe-Diarize-JA-NSFW-BF16.gguf"
    bundled_m.write_bytes(b"B" * 4096)
    bundled_p.write_bytes(b"P" * 2048)
    write_active_asr_manifest(
        ws,
        repo="jaykwok/MOSS-Transcribe-Diarize-JA-NSFW-GGUF",
        revision="a" * 40,
        model_file=bundled_m.name,
        mmproj_file=bundled_p.name,
        model_path=bundled_m,
        mmproj_path=bundled_p,
        model_sha256="1" * 64,
        mmproj_sha256="2" * 64,
        installed_via="bundled",
    )

    # 2. Switch config to a custom vanilla MOSS repo BEFORE downloading it:
    #    must NOT fail-closed due to old bundled manifest, and must keep `asr-managed/` until custom weights exist.
    custom_repo_id = "OpenMOSS/MOSS-GGUF"
    snap_custom = settings.save(
        {
            "ASR_MODEL_REPO": custom_repo_id,
            "ASR_MODEL_FILE": "moss.gguf",
            "ASR_MMPROJ_FILE": "mmproj.gguf",
        }
    )
    prot_before = build_storage_protection(ws, snap_custom)
    assert prot_before.model_protection_ok is True
    assert prot_before.active_asr_present is False
    sum_before = scan_storage(ws, snap_custom, prot_before)
    assert not any(it["id"].startswith("asr-managed:") for it in sum_before["obsolete_models"])

    # 3. Once custom vanilla MOSS is downloaded into `models/hub/`, it is protected and old bundled `asr-managed/` is cleanable.
    hub_dir = ws.models_dir / "hub"
    custom_repo, custom_files = _create_hf_hub_revision(
        hub_dir,
        custom_repo_id,
        "c" * 40,
        {
            "moss.gguf": b"V" * 5000,
            "mmproj.gguf": b"M" * 3000,
        },
        ref_name="main",
    )
    prot_custom = build_storage_protection(ws, snap_custom)
    assert prot_custom.model_protection_ok is True
    assert prot_custom.active_asr_present is True
    obs_custom = {it["id"]: it for it in scan_storage(ws, snap_custom, prot_custom)["obsolete_models"]}
    assert "asr-managed:aaaa1111bbbb" in obs_custom
    assert not any("OpenMOSS" in k for k in obs_custom)

    # 4. Switch config back to bundled MOSS: bundled `asr-managed/` is protected again, and custom MOSS in `models/hub/` becomes cleanable.
    snap_back = settings.reset(["ASR_MODEL_REPO", "ASR_MODEL_FILE", "ASR_MMPROJ_FILE"])
    prot_back = build_storage_protection(ws, snap_back)
    obs_back = {it["id"]: it for it in scan_storage(ws, snap_back, prot_back)["obsolete_models"]}
    assert "asr-managed:aaaa1111bbbb" not in obs_back
    custom_hub_id = f"hub:{custom_repo_id}:{'c' * 40}"
    assert custom_hub_id in obs_back
    clean_custom = clean_storage(ws, snap_back, prot_back, categories=[], model_item_ids=[custom_hub_id])
    assert clean_custom["freed_bytes"] > 0
    assert not custom_repo.exists()
    assert not custom_files["moss.gguf"].exists()
    assert bundled_m.is_file()

    # 5. Same-repo quant switch: Q4 + Q8 in the same `tencent/Hy-MT3-7B-GGUF` revision.
    #    Switching config to Q8 protects Q8 and exposes Q4 as an individual `hub-file:` item.
    hymt_rev = "d" * 40
    _hymt_repo, hymt_files = _create_hf_hub_revision(
        hub_dir,
        "tencent/Hy-MT3-7B-GGUF",
        hymt_rev,
        {
            "Hy-MT3-7B-Q4_K_M.gguf": b"4" * 4096,
            "Hy-MT3-7B-Q8_0.gguf": b"8" * 8192,
        },
        ref_name="main",
    )
    snap_q8 = settings.save({"LOCAL_TRANSLATION_MODEL_FILE": "Hy-MT3-7B-Q8_0.gguf"})
    prot_q8 = build_storage_protection(ws, snap_q8)
    obs_q8 = {it["id"]: it for it in scan_storage(ws, snap_q8, prot_q8)["obsolete_models"]}
    q4_file_id = f"hub-file:tencent/Hy-MT3-7B-GGUF:{hymt_rev}:Hy-MT3-7B-Q4_K_M.gguf"
    assert q4_file_id in obs_q8
    assert not any("Q8_0" in k for k in obs_q8)

    res_q4 = clean_storage(ws, snap_q8, prot_q8, categories=[], model_item_ids=[q4_file_id])
    assert res_q4["freed_bytes"] >= 4096
    assert not hymt_files["Hy-MT3-7B-Q4_K_M.gguf"].exists()
    assert hymt_files["Hy-MT3-7B-Q8_0.gguf"].is_file()

    # 6. Switching to an explicit external `LOCAL_TRANSLATION_GGUF_PATH` unprotects the old `tencent/Hy-MT3-7B-GGUF` Hub repo.
    ext_gguf = tmp_path / "external_translator.gguf"
    ext_gguf.write_bytes(b"E" * 2048)
    snap_ext = settings.save({"LOCAL_TRANSLATION_GGUF_PATH": str(ext_gguf)})
    prot_ext = build_storage_protection(ws, snap_ext)
    obs_ext = {it["id"]: it for it in scan_storage(ws, snap_ext, prot_ext)["obsolete_models"]}
    assert f"hub:tencent/Hy-MT3-7B-GGUF:{hymt_rev}" in obs_ext


def test_storage_audit_snapshot_stranger_sharded_gguf_and_web_reload(tmp_path: Path) -> None:
    from web.runtime import WebRuntime

    ws = WorkspacePaths(tmp_path / "ws2")
    ws.ensure_runtime_dirs()
    hub_dir = ws.models_dir / "hub"

    # P1-3: Stranger `.srt` placed inside an HF snapshot (directly or in a nested subdir) blocks repo/revision deletion.
    stranger_rev = "e" * 40
    stranger_repo, _ = _create_hf_hub_revision(
        hub_dir,
        "Other/NestedNoteRepo",
        stranger_rev,
        {"weights.gguf": b"W" * 2048},
        ref_name="main",
    )
    nested_note = stranger_repo / "snapshots" / stranger_rev / "notes" / "sample-b.srt"
    nested_note.parent.mkdir(parents=True, exist_ok=True)
    nested_note.write_text("user subtitle", encoding="utf-8")

    # R2-2: Stranger `.srt` under `blobs/` or `.no_exist/` also protects the repo, while standard `.txt` (e.g. vocab.txt) stays cleanable.
    blob_stranger_repo, _ = _create_hf_hub_revision(
        hub_dir,
        "Other/BlobNoteRepo",
        "1" * 40,
        {"weights.gguf": b"B" * 1024},
        ref_name="main",
    )
    (blob_stranger_repo / "blobs" / "sample-c.srt").write_text("user sub", encoding="utf-8")

    noexist_stranger_repo, _ = _create_hf_hub_revision(
        hub_dir,
        "Other/NoExistNoteRepo",
        "2" * 40,
        {"weights.gguf": b"N" * 1024},
        ref_name="main",
    )
    ne_file = noexist_stranger_repo / ".no_exist" / ("2" * 40) / "sample-d.srt"
    ne_file.parent.mkdir(parents=True, exist_ok=True)
    ne_file.write_text("user sub", encoding="utf-8")

    valid_txt_repo, _ = _create_hf_hub_revision(
        hub_dir,
        "Other/ValidTxtModel",
        "3" * 40,
        {"weights.gguf": b"T" * 1024, "vocab.txt": b"tok1\ntok2\n"},
        ref_name="main",
    )

    snap = SettingsManager(ws).current()
    prot = build_storage_protection(ws, snap)
    obs = {it["id"]: it for it in scan_storage(ws, snap, prot)["obsolete_models"]}
    assert not any("NestedNoteRepo" in k for k in obs)
    assert not any("BlobNoteRepo" in k for k in obs)
    assert not any("NoExistNoteRepo" in k for k in obs)
    assert f"hub:Other/ValidTxtModel:{'3' * 40}" in obs
    assert nested_note.is_file()
    assert valid_txt_repo.is_dir()

    # P2-2: Sharded GGUF (`-00001-of-00002.gguf` + `-00002-of-00002.gguf`) keeps sibling shards protected,
    # while still exposing an unrelated unused quant in the same revision.
    shard_rev = "f" * 40
    _shard_repo, shard_files = _create_hf_hub_revision(
        hub_dir,
        "Vendor/Sharded-GGUF",
        shard_rev,
        {
            "model-Q8-00001-of-00002.gguf": b"1" * 4096,
            "model-Q8-00002-of-00002.gguf": b"2" * 4096,
            "model-Q4_K_M.gguf": b"4" * 2048,
        },
        ref_name="main",
    )
    settings = SettingsManager(ws)
    snap_shard = settings.save(
        {
            "LOCAL_TRANSLATION_MODEL_REPO": "Vendor/Sharded-GGUF",
            "LOCAL_TRANSLATION_MODEL_FILE": "model-Q8-00001-of-00002.gguf",
        }
    )
    prot_shard = build_storage_protection(ws, snap_shard)
    obs_shard = {it["id"]: it for it in scan_storage(ws, snap_shard, prot_shard)["obsolete_models"]}
    assert not any("00001-of-00002" in k or "00002-of-00002" in k for k in obs_shard)
    assert f"hub-file:Vendor/Sharded-GGUF:{shard_rev}:model-Q4_K_M.gguf" in obs_shard
    assert shard_files["model-Q8-00002-of-00002.gguf"].is_file()

    # P1-4: WebRuntime reloads `config/config.json` from disk before storage_summary & cleanup so external CLI
    # model switches immediately protect the newly active weight instead of listing it as obsolete.
    hymt_rev = "a" * 40
    _create_hf_hub_revision(
        hub_dir,
        "tencent/Hy-MT3-7B-GGUF",
        hymt_rev,
        {
            "Hy-MT3-7B-Q4_K_M.gguf": b"4" * 4096,
            "Hy-MT3-7B-Q8_0.gguf": b"8" * 8192,
        },
        ref_name="main",
    )
    settings.save(
        {
            "LOCAL_TRANSLATION_MODEL_REPO": "tencent/Hy-MT3-7B-GGUF",
            "LOCAL_TRANSLATION_MODEL_FILE": "Hy-MT3-7B-Q4_K_M.gguf",
        }
    )
    rt = WebRuntime(paths=ws)
    try:
        # External CLI process updates config.json to Q8_0 after WebRuntime already started.
        SettingsManager(ws).save({"LOCAL_TRANSLATION_MODEL_FILE": "Hy-MT3-7B-Q8_0.gguf"})
        web_sum = rt.storage_summary()
        web_obs = {it["id"]: it for it in web_sum["obsolete_models"]}
        assert not any("Q8_0" in k for k in web_obs)
        assert f"hub-file:tencent/Hy-MT3-7B-GGUF:{hymt_rev}:Hy-MT3-7B-Q4_K_M.gguf" in web_obs
    finally:
        rt.shutdown()
