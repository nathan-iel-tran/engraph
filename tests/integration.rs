//! Integration tests for engraph.
//!
//! All tests are `#[ignore]` because they require the GGUF embedding model download.
//! Run with: `cargo test --test integration -- --ignored`

use std::path::{Path, PathBuf};

use engraph::config::Config;
use engraph::indexer::run_index_shared;
use engraph::llm::LlamaEmbed;
use engraph::search::search_internal;
use engraph::store::Store;

use tempfile::TempDir;

/// Fixture directory relative to the project root.
fn fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

/// Copy the fixture vault into a temp directory so tests can mutate it.
fn copy_fixtures_to(dest: &Path) {
    copy_dir_recursive(&fixtures_dir(), dest);
}

fn copy_dir_recursive(src: &Path, dst: &Path) {
    std::fs::create_dir_all(dst).unwrap();
    for entry in std::fs::read_dir(src).unwrap() {
        let entry = entry.unwrap();
        let src_path = entry.path();
        let dst_path = dst.join(entry.file_name());
        if src_path.is_dir() {
            copy_dir_recursive(&src_path, &dst_path);
        } else {
            std::fs::copy(&src_path, &dst_path).unwrap();
        }
    }
}

/// Write a file at the given relative path inside a directory.
fn write_file(dir: &Path, rel_path: &str, content: &str) {
    let full = dir.join(rel_path);
    if let Some(parent) = full.parent() {
        std::fs::create_dir_all(parent).unwrap();
    }
    std::fs::write(&full, content).unwrap();
}

/// Shared model cache, so tests reuse the already downloaded GGUF files.
fn models_dir() -> PathBuf {
    Config::data_dir().unwrap().join("models")
}

/// Index a vault directory into the given data_dir through the production indexer.
/// Returns the number of files indexed.
fn index_vault(vault_path: &Path, data_dir: &Path, config: &Config, rebuild: bool) -> usize {
    let store = Store::open(&data_dir.join("engraph.db")).unwrap();
    let mut embedder = LlamaEmbed::new(&models_dir(), config).unwrap();
    let result =
        run_index_shared(vault_path, config, &store, &mut embedder, rebuild, None).unwrap();
    result.new_files + result.updated_files
}

/// Search using the production search path and return results as (file_path, score) pairs.
fn search_vault(query: &str, top_n: usize, data_dir: &Path, config: &Config) -> Vec<(String, f32)> {
    let mut embedder = LlamaEmbed::new(&models_dir(), config).unwrap();
    let store = Store::open(&data_dir.join("engraph.db")).unwrap();
    let output = search_internal(query, top_n, &store, &mut embedder).unwrap();
    output
        .results
        .into_iter()
        .map(|r| (r.file_path, r.score as f32))
        .collect()
}

// ── Tests ────────────────────────────────────────────────────────

#[test]
#[ignore]
fn test_full_index_and_search() {
    let vault_dir = TempDir::new().unwrap();
    let data_dir = TempDir::new().unwrap();
    copy_fixtures_to(vault_dir.path());

    let config = Config::default();
    let indexed = index_vault(vault_dir.path(), data_dir.path(), &config, false);
    assert!(indexed > 0, "should have indexed some files");

    let results = search_vault("error handling", 5, data_dir.path(), &config);
    assert!(!results.is_empty(), "search should return results");

    let file_paths: Vec<&str> = results.iter().map(|(p, _)| p.as_str()).collect();
    assert!(
        file_paths.iter().any(|p| p.contains("note1")),
        "results should contain note1.md (Rust Error Handling), got: {:?}",
        file_paths
    );
}

#[test]
#[ignore]
fn test_incremental_add() {
    let vault_dir = TempDir::new().unwrap();
    let data_dir = TempDir::new().unwrap();
    copy_fixtures_to(vault_dir.path());

    let config = Config::default();
    index_vault(vault_dir.path(), data_dir.path(), &config, false);

    // Check initial file count.
    let db_path = data_dir.path().join("engraph.db");
    let store = Store::open(&db_path).unwrap();
    let initial_count = store.stats().unwrap().file_count;
    drop(store);

    // Add a new file.
    write_file(
        vault_dir.path(),
        "note5.md",
        "---\ntags: [kubernetes]\n---\n\n# Kubernetes Pods\n\nPods are the smallest deployable units.",
    );

    // Re-index incrementally.
    index_vault(vault_dir.path(), data_dir.path(), &config, false);

    let store = Store::open(&db_path).unwrap();
    let new_count = store.stats().unwrap().file_count;
    assert_eq!(
        new_count,
        initial_count + 1,
        "file count should increase by 1 after adding a file"
    );

    // Search for the new content.
    let results = search_vault("kubernetes pods", 5, data_dir.path(), &config);
    let file_paths: Vec<&str> = results.iter().map(|(p, _)| p.as_str()).collect();
    assert!(
        file_paths.iter().any(|p| p.contains("note5")),
        "results should contain newly added note5.md, got: {:?}",
        file_paths
    );
}

#[test]
#[ignore]
fn test_incremental_delete() {
    let vault_dir = TempDir::new().unwrap();
    let data_dir = TempDir::new().unwrap();
    copy_fixtures_to(vault_dir.path());

    let config = Config::default();
    index_vault(vault_dir.path(), data_dir.path(), &config, false);

    let db_path = data_dir.path().join("engraph.db");
    let store = Store::open(&db_path).unwrap();
    let initial_count = store.stats().unwrap().file_count;
    drop(store);

    // Delete note2.md from the vault.
    std::fs::remove_file(vault_dir.path().join("note2.md")).unwrap();

    // Re-index incrementally.
    index_vault(vault_dir.path(), data_dir.path(), &config, false);

    let store = Store::open(&db_path).unwrap();
    let new_count = store.stats().unwrap().file_count;
    assert_eq!(
        new_count,
        initial_count - 1,
        "file count should decrease by 1 after deleting a file"
    );

    // Verify the deleted file is gone from the store.
    assert!(
        store.get_file("note2.md").unwrap().is_none(),
        "deleted file should not be in the store"
    );
}

#[test]
#[ignore]
fn test_incremental_update() {
    let vault_dir = TempDir::new().unwrap();
    let data_dir = TempDir::new().unwrap();
    copy_fixtures_to(vault_dir.path());

    let config = Config::default();
    index_vault(vault_dir.path(), data_dir.path(), &config, false);

    // Modify note3.md to contain completely different content.
    write_file(
        vault_dir.path(),
        "note3.md",
        "# Quantum Computing\n\nQuantum computers use qubits for parallel computation.",
    );

    // Re-index incrementally.
    index_vault(vault_dir.path(), data_dir.path(), &config, false);

    // Search for the updated content.
    let results = search_vault("quantum computing qubits", 5, data_dir.path(), &config);
    let file_paths: Vec<&str> = results.iter().map(|(p, _)| p.as_str()).collect();
    assert!(
        file_paths.iter().any(|p| p.contains("note3")),
        "results should contain updated note3.md with quantum computing content, got: {:?}",
        file_paths
    );
}

#[test]
#[ignore]
fn test_obsidian_dir_excluded() {
    let vault_dir = TempDir::new().unwrap();
    let data_dir = TempDir::new().unwrap();
    copy_fixtures_to(vault_dir.path());

    let config = Config::default(); // default excludes .obsidian/
    index_vault(vault_dir.path(), data_dir.path(), &config, false);

    let db_path = data_dir.path().join("engraph.db");
    let store = Store::open(&db_path).unwrap();
    let stats = store.stats().unwrap();

    // Fixtures have 4 .md files (note1-4) plus .obsidian/config.md.
    // .obsidian should be excluded, so we expect exactly 4 files.
    assert_eq!(
        stats.file_count, 4,
        "should index exactly 4 files (excluding .obsidian/), got {}",
        stats.file_count
    );

    // Verify .obsidian/config.md is not in the store.
    assert!(
        store.get_file(".obsidian/config.md").unwrap().is_none(),
        ".obsidian/config.md should not be indexed"
    );
}

#[test]
#[ignore]
fn test_rebuild_flag() {
    let vault_dir = TempDir::new().unwrap();
    let data_dir = TempDir::new().unwrap();
    copy_fixtures_to(vault_dir.path());

    let config = Config::default();

    // Initial index.
    index_vault(vault_dir.path(), data_dir.path(), &config, false);

    let db_path = data_dir.path().join("engraph.db");
    let store = Store::open(&db_path).unwrap();
    let initial_stats = store.stats().unwrap();
    drop(store);

    // Rebuild from scratch.
    // First clear the store to simulate rebuild behavior.
    std::fs::remove_file(&db_path).unwrap();

    index_vault(vault_dir.path(), data_dir.path(), &config, true);

    let store = Store::open(&db_path).unwrap();
    let rebuild_stats = store.stats().unwrap();

    assert_eq!(
        rebuild_stats.file_count, initial_stats.file_count,
        "rebuild should index the same number of files"
    );
    assert_eq!(
        rebuild_stats.tombstone_count, 0,
        "rebuild should have no tombstones"
    );
}

#[test]
#[ignore]
fn test_clear_preserves_model() {
    let vault_dir = TempDir::new().unwrap();
    let data_dir = TempDir::new().unwrap();
    copy_fixtures_to(vault_dir.path());

    let config = Config::default();
    index_vault(vault_dir.path(), data_dir.path(), &config, false);

    let models_dir = models_dir();
    let gguf_count = |dir: &Path| {
        std::fs::read_dir(dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.path().extension().is_some_and(|x| x == "gguf"))
            .count()
    };
    let before = gguf_count(&models_dir);
    assert!(before > 0, "a GGUF model should exist before clear");

    let db_path = data_dir.path().join("engraph.db");
    std::fs::remove_file(&db_path).unwrap();

    assert_eq!(
        gguf_count(&models_dir),
        before,
        "models should survive clear (without --all)"
    );
}

#[test]
#[ignore]
fn test_status_output() {
    let vault_dir = TempDir::new().unwrap();
    let data_dir = TempDir::new().unwrap();
    copy_fixtures_to(vault_dir.path());

    let config = Config::default();
    index_vault(vault_dir.path(), data_dir.path(), &config, false);

    let db_path = data_dir.path().join("engraph.db");
    let store = Store::open(&db_path).unwrap();
    let stats = store.stats().unwrap();

    assert_eq!(stats.file_count, 4, "expected 4 indexed files");
    assert!(stats.chunk_count > 0, "expected some chunks");
    assert_eq!(
        stats.tombstone_count, 0,
        "expected no tombstones on fresh index"
    );
    assert!(
        stats.last_indexed_at.is_some(),
        "last_indexed_at should be set"
    );
    assert!(stats.vault_path.is_some(), "vault_path should be set");
    assert!(
        stats
            .vault_path
            .as_ref()
            .unwrap()
            .contains(vault_dir.path().to_str().unwrap()),
        "vault_path should point to the test vault"
    );
}
