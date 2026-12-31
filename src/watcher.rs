use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use notify::RecursiveMode;
use notify_debouncer_full::{DebouncedEvent, new_debouncer};
use tokio::sync::Mutex;
use tokio::sync::mpsc;
use tokio::sync::oneshot;

use crate::config::Config;
use crate::indexer;
use crate::llm::EmbedModel;
use crate::placement;
use crate::profile::VaultProfile;
use crate::serve::RecentWrites;
use crate::store::{FileRecord, Store};

/// Start the file watcher and consumer. Returns a thread handle for the producer
/// and a shutdown sender. On startup, runs a reconciliation index to catch any
/// changes that occurred while the server was down, then begins watching for
/// real-time file changes.
pub fn start_watcher(
    store: Arc<Mutex<Store>>,
    embedder: Arc<Mutex<Box<dyn EmbedModel + Send>>>,
    vault_path: Arc<PathBuf>,
    profile: Arc<Option<VaultProfile>>,
    config: Config,
    exclude: Vec<String>,
    recent_writes: RecentWrites,
) -> anyhow::Result<(std::thread::JoinHandle<()>, oneshot::Sender<()>)> {
    let (tx, rx) = mpsc::channel::<Vec<WatchEvent>>(64);
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();

    // Start producer (begins buffering events immediately)
    let producer_handle = start_producer(vault_path.as_ref().clone(), exclude, tx, shutdown_rx);

    // Spawn consumer task
    let store_clone = store.clone();
    let embedder_clone = embedder.clone();
    let vault_clone = vault_path.clone();
    let profile_clone = profile.clone();
    let config_clone = config.clone();
    tokio::spawn(async move {
        // Startup reconciliation: run index to catch changes since last shutdown
        {
            let store_lock = store_clone.lock().await;
            let mut embedder_lock = embedder_clone.lock().await;
            if let Err(e) = crate::indexer::run_index_shared(
                &vault_clone,
                &config_clone,
                &store_lock,
                &mut *embedder_lock,
                false,
                profile_clone.as_ref().as_ref(),
            ) {
                tracing::warn!("Startup reconciliation failed: {:#}", e);
            }
        }

        // Then consume events
        run_consumer(
            rx,
            store_clone,
            embedder_clone,
            vault_clone,
            profile_clone,
            config_clone,
            recent_writes,
        )
        .await;
    });

    Ok((producer_handle, shutdown_tx))
}

/// Events sent from the watcher producer to the consumer.
#[derive(Debug, Clone)]
pub enum WatchEvent {
    /// File content was modified or a new file was created.
    Changed(PathBuf),
    /// File was deleted.
    Deleted(PathBuf),
    /// File was moved/renamed (detected via content hash or inode tracking).
    Moved { from: PathBuf, to: PathBuf },
    /// macOS FSEvents buffer overflow — full rescan needed.
    FullRescan,
}

/// Start the producer thread. Returns thread handle.
/// The producer watches the vault, debounces events, and sends batches to tx.
pub fn start_producer(
    vault_path: PathBuf,
    exclude: Vec<String>,
    tx: mpsc::Sender<Vec<WatchEvent>>,
    mut shutdown_rx: oneshot::Receiver<()>,
) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        // Create std channel for debouncer events
        let (debouncer_tx, debouncer_rx) = std::sync::mpsc::channel();

        let mut debouncer = match new_debouncer(Duration::from_secs(2), None, debouncer_tx) {
            Ok(d) => d,
            Err(e) => {
                tracing::error!("Failed to create file watcher: {}", e);
                return;
            }
        };

        if let Err(e) = debouncer.watch(&vault_path, RecursiveMode::Recursive) {
            tracing::error!("Failed to watch {:?}: {}", vault_path, e);
            return;
        }

        tracing::info!("File watcher started for {:?}", vault_path);

        loop {
            // Check shutdown (non-blocking)
            if shutdown_rx.try_recv().is_ok() {
                tracing::info!("Watcher shutting down");
                break;
            }

            match debouncer_rx.recv_timeout(Duration::from_millis(500)) {
                Ok(Ok(events)) => {
                    let watch_events = process_debounced_events(&events, &vault_path, &exclude);
                    if !watch_events.is_empty() && tx.blocking_send(watch_events).is_err() {
                        tracing::info!("Consumer gone, watcher exiting");
                        break;
                    }
                }
                Ok(Err(errors)) => {
                    for e in errors {
                        tracing::warn!("Watcher error: {:?}", e);
                    }
                }
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => continue,
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }
    })
}

/// Convert `DebouncedEvent`s to `WatchEvent`s, filtering to `.md` files.
fn process_debounced_events(
    events: &[DebouncedEvent],
    vault_path: &Path,
    exclude: &[String],
) -> Vec<WatchEvent> {
    let mut result = Vec::new();

    for debounced in events {
        let event = &debounced.event; // Access the inner notify::Event

        let paths: Vec<&PathBuf> = event
            .paths
            .iter()
            .filter(|p| p.extension().map(|e| e == "md").unwrap_or(false))
            .filter(|p| !is_excluded(p, vault_path, exclude))
            .collect();

        if paths.is_empty() {
            continue;
        }

        use notify::EventKind;
        match &event.kind {
            EventKind::Create(_) | EventKind::Modify(_) => {
                for path in paths {
                    result.push(WatchEvent::Changed(path.clone()));
                }
            }
            EventKind::Remove(_) => {
                for path in paths {
                    result.push(WatchEvent::Deleted(path.clone()));
                }
            }
            EventKind::Other => {
                result.push(WatchEvent::FullRescan);
            }
            _ => {}
        }
    }

    result
}

fn is_excluded(path: &Path, vault_path: &Path, exclude: &[String]) -> bool {
    let rel = path.strip_prefix(vault_path).unwrap_or(path);
    crate::indexer::is_path_excluded(&rel.to_string_lossy(), exclude)
}

/// Detect file moves by matching `Deleted` + `Changed` pairs via content hash.
///
/// When a file is moved, the OS reports a delete at the old path and a create at
/// the new path. We match these by comparing the stored content hash (for the
/// deleted file) against the on-disk content hash (for the new file). Matched
/// pairs are replaced with `Moved { from, to }` events.
fn detect_moves(events: &mut Vec<WatchEvent>, store: &Store, vault_path: &Path) {
    // Collect deletion paths and their stored content hashes.
    let mut deletion_hashes: HashMap<String, PathBuf> = HashMap::new();
    for event in events.iter() {
        if let WatchEvent::Deleted(path) = event {
            let rel = path
                .strip_prefix(vault_path)
                .unwrap_or(path)
                .to_string_lossy()
                .to_string();
            if let Ok(Some(record)) = store.get_file(&rel) {
                deletion_hashes.insert(record.content_hash.clone(), path.clone());
            }
        }
    }

    if deletion_hashes.is_empty() {
        return;
    }

    // Collect creation paths (Changed events for files NOT already in store = new files).
    let mut creation_hashes: HashMap<String, PathBuf> = HashMap::new();
    for event in events.iter() {
        if let WatchEvent::Changed(path) = event {
            let rel = path
                .strip_prefix(vault_path)
                .unwrap_or(path)
                .to_string_lossy()
                .to_string();
            // Only consider files not already in the store (truly new files).
            if store.get_file(&rel).ok().flatten().is_none()
                && let Ok(hash) = indexer::compute_file_hash(path)
            {
                creation_hashes.insert(hash, path.clone());
            }
        }
    }

    // Match deletions to creations by content hash.
    let mut moves: Vec<(PathBuf, PathBuf)> = Vec::new();
    for (hash, del_path) in &deletion_hashes {
        if let Some(create_path) = creation_hashes.get(hash) {
            moves.push((del_path.clone(), create_path.clone()));
        }
    }

    if moves.is_empty() {
        return;
    }

    // Replace matched pairs with Moved events.
    let move_from_set: std::collections::HashSet<PathBuf> =
        moves.iter().map(|(from, _)| from.clone()).collect();
    let move_to_set: std::collections::HashSet<PathBuf> =
        moves.iter().map(|(_, to)| to.clone()).collect();

    events.retain(|event| match event {
        WatchEvent::Deleted(p) => !move_from_set.contains(p),
        WatchEvent::Changed(p) => !move_to_set.contains(p),
        _ => true,
    });

    for (from, to) in moves {
        tracing::info!(from = %from.display(), to = %to.display(), "detected file move");
        events.push(WatchEvent::Moved { from, to });
    }
}

/// Check if a file was recently written by an MCP tool (so the watcher should skip it).
/// Returns true if the file's current mtime matches the recorded write mtime.
async fn is_recent_write(recent_writes: &RecentWrites, path: &Path) -> bool {
    let mut map = recent_writes.lock().await;
    if let Some(recorded_mtime) = map.get(path) {
        if let Ok(meta) = std::fs::metadata(path)
            && let Ok(current_mtime) = meta.modified()
            && current_mtime == *recorded_mtime
        {
            // Match — this file was written by us; remove entry and skip
            map.remove(path);
            return true;
        }
        // mtime doesn't match (file was modified again externally) — remove stale entry
        map.remove(path);
    }
    false
}

struct IndexStamp {
    record: FileRecord,
    vector_ids: Vec<u64>,
}

/// File records and chunk vector ids exactly as `index_file` left them after a watcher-driven index.
type IndexStamps = HashMap<String, IndexStamp>;

fn record_stamp(store: &Store, stamps: &mut IndexStamps, rel: &str) {
    let Ok(Some(record)) = store.get_file(rel) else {
        stamps.remove(rel);
        return;
    };
    let Ok(vector_ids) = store.get_vector_ids_for_file(record.id) else {
        stamps.remove(rel);
        return;
    };
    stamps.insert(rel.to_string(), IndexStamp { record, vector_ids });
}

fn disk_mtime(path: &Path) -> Option<i64> {
    let modified = std::fs::metadata(path).ok()?.modified().ok()?;
    let secs = modified
        .duration_since(std::time::UNIX_EPOCH)
        .ok()?
        .as_secs();
    Some(secs as i64)
}

/// Decide whether a Changed event can skip re-indexing.
///
/// Hash equality alone is not enough: writer paths (move, soft delete,
/// metadata edits) leave records whose hash matches the disk but whose chunks,
/// note date or tags were not rebuilt. So the skip applies only when the stored
/// record is field-for-field the one this watcher's own `index_file` call
/// produced and still owns the same chunk vectors; any later write replaces the
/// record or its chunks and defeats the match (file ids can be reused and
/// `indexed_at` has one-second resolution, so the record alone is not proof).
/// On a skip the stored mtime is refreshed so writer mtime-conflict checks hold.
/// Returns the file id when the event is skipped.
fn skip_unchanged(
    store: &Store,
    stamps: &mut IndexStamps,
    rel: &str,
    path: &Path,
    disk_hash: &str,
) -> Option<i64> {
    let stamp = stamps.get(rel)?;
    let record = store.get_file(rel).ok().flatten()?;
    if record.content_hash != disk_hash || record != stamp.record {
        return None;
    }
    let vector_ids = store.get_vector_ids_for_file(record.id).ok()?;
    if vector_ids != stamp.vector_ids {
        return None;
    }
    if let Some(mtime) = disk_mtime(path)
        && mtime != record.mtime
    {
        store.update_file_mtime(rel, mtime).ok()?;
        record_stamp(store, stamps, rel);
    }
    Some(record.id)
}

/// Consumer async task that processes batches of watch events.
///
/// Two-pass processing:
/// - Pass 1: Apply mutations (index/remove/rename files)
/// - Pass 2: Rebuild edges for affected files
pub async fn run_consumer(
    mut rx: mpsc::Receiver<Vec<WatchEvent>>,
    store: Arc<Mutex<Store>>,
    embedder: Arc<Mutex<Box<dyn EmbedModel + Send>>>,
    vault_path: Arc<PathBuf>,
    profile: Arc<Option<VaultProfile>>,
    config: Config,
    recent_writes: RecentWrites,
) {
    tracing::info!("Watcher consumer started");
    let mut stamps: IndexStamps = HashMap::new();

    while let Some(mut events) = rx.recv().await {
        tracing::info!(count = events.len(), "processing event batch");

        // Move detection (needs store lock briefly)
        {
            let store_guard = store.lock().await;
            detect_moves(&mut events, &store_guard, &vault_path);
        }

        let mut affected_file_ids: Vec<i64> = Vec::new();
        let mut had_full_rescan = false;

        // Pass 1: mutations (one event at a time)
        for event in &events {
            match event {
                WatchEvent::Changed(path) => {
                    // Skip files recently written by MCP tools to avoid redundant re-indexing
                    if is_recent_write(&recent_writes, path).await {
                        tracing::debug!(path = %path.display(), "skipping re-index for MCP-written file");
                        continue;
                    }

                    let rel = path
                        .strip_prefix(vault_path.as_ref())
                        .unwrap_or(path)
                        .to_string_lossy()
                        .to_string();

                    let content = match std::fs::read_to_string(path) {
                        Ok(c) => c,
                        Err(e) => {
                            tracing::warn!(path = %path.display(), error = %e, "failed to read changed file, skipping");
                            continue;
                        }
                    };

                    let content_hash = match indexer::compute_file_hash(path) {
                        Ok(h) => h,
                        Err(e) => {
                            tracing::warn!(path = %path.display(), error = %e, "failed to hash changed file, skipping");
                            continue;
                        }
                    };

                    let store_guard = store.lock().await;
                    if let Some(file_id) =
                        skip_unchanged(&store_guard, &mut stamps, &rel, path, &content_hash)
                    {
                        tracing::debug!(path = %rel, "content unchanged since last watcher index, skipping");
                        affected_file_ids.push(file_id);
                        continue;
                    }
                    // Check if file is new (not yet in store) before indexing
                    let is_new_file = store_guard.get_file(&rel).ok().flatten().is_none();

                    let mut embedder_guard = embedder.lock().await;
                    match indexer::index_file(
                        &rel,
                        &content,
                        &content_hash,
                        &store_guard,
                        &mut *embedder_guard,
                        &vault_path,
                        &config,
                    ) {
                        Ok(result) => {
                            tracing::info!(
                                path = %rel,
                                file_id = result.file_id,
                                chunks = result.total_chunks,
                                "indexed changed file"
                            );
                            affected_file_ids.push(result.file_id);
                            record_stamp(&store_guard, &mut stamps, &rel);

                            // Adjust folder centroid for newly added files
                            if is_new_file
                                && let Ok(vectors) =
                                    store_guard.get_chunk_vectors_for_file(result.file_id)
                                && !vectors.is_empty()
                            {
                                let dim = vectors[0].len();
                                let mut mean = vec![0.0f32; dim];
                                for v in &vectors {
                                    for (i, val) in v.iter().enumerate() {
                                        mean[i] += val;
                                    }
                                }
                                let n = vectors.len() as f32;
                                for val in &mut mean {
                                    *val /= n;
                                }

                                let folder = std::path::Path::new(&rel)
                                    .parent()
                                    .map(|p| p.to_string_lossy().to_string())
                                    .unwrap_or_default();
                                if let Err(e) =
                                    store_guard.adjust_folder_centroid(&folder, &mean, true)
                                {
                                    tracing::warn!(
                                        path = %rel,
                                        error = %e,
                                        "failed to adjust centroid for new file"
                                    );
                                }
                            }
                        }
                        Err(e) => {
                            tracing::warn!(path = %rel, error = %e, "failed to index changed file");
                        }
                    }
                    drop(embedder_guard);
                    drop(store_guard);
                }

                WatchEvent::Deleted(path) => {
                    let rel = path
                        .strip_prefix(vault_path.as_ref())
                        .unwrap_or(path)
                        .to_string_lossy()
                        .to_string();

                    stamps.remove(&rel);
                    let store_guard = store.lock().await;

                    // Capture mean vector BEFORE removal for centroid adjustment
                    let mean_vec_and_folder =
                        store_guard.get_file(&rel).ok().flatten().and_then(|file| {
                            let vectors = store_guard.get_chunk_vectors_for_file(file.id).ok()?;
                            if vectors.is_empty() {
                                return None;
                            }
                            let dim = vectors[0].len();
                            let mut mean = vec![0.0f32; dim];
                            for v in &vectors {
                                for (i, val) in v.iter().enumerate() {
                                    mean[i] += val;
                                }
                            }
                            let n = vectors.len() as f32;
                            for val in &mut mean {
                                *val /= n;
                            }
                            let folder = std::path::Path::new(&rel)
                                .parent()
                                .map(|p| p.to_string_lossy().to_string())
                                .unwrap_or_default();
                            Some((mean, folder))
                        });

                    match indexer::remove_file(&rel, &store_guard) {
                        Ok(()) => {
                            tracing::info!(path = %rel, "removed deleted file from index");

                            // Adjust folder centroid after successful removal
                            if let Some((mean, folder)) = mean_vec_and_folder
                                && let Err(e) =
                                    store_guard.adjust_folder_centroid(&folder, &mean, false)
                            {
                                tracing::warn!(
                                    path = %rel,
                                    error = %e,
                                    "failed to adjust centroid for deleted file"
                                );
                            }
                        }
                        Err(e) => {
                            tracing::warn!(path = %rel, error = %e, "failed to remove deleted file");
                        }
                    }
                    drop(store_guard);
                }

                WatchEvent::Moved { from, to } => {
                    let old_rel = from
                        .strip_prefix(vault_path.as_ref())
                        .unwrap_or(from)
                        .to_string_lossy()
                        .to_string();
                    let new_rel = to
                        .strip_prefix(vault_path.as_ref())
                        .unwrap_or(to)
                        .to_string_lossy()
                        .to_string();

                    stamps.remove(&old_rel);
                    stamps.remove(&new_rel);

                    // Phase 1: Store operations under lock
                    let needs_frontmatter_strip = {
                        let store_guard = store.lock().await;
                        match indexer::rename_file(&old_rel, &new_rel, &store_guard) {
                            Ok(()) => {
                                tracing::info!(from = %old_rel, to = %new_rel, "renamed file in index");
                                // Track the file_id for edge rebuild
                                if let Ok(Some(record)) = store_guard.get_file(&new_rel) {
                                    affected_file_ids.push(record.id);
                                }

                                // Placement correction detection
                                if let Ok(content) = std::fs::read_to_string(to) {
                                    let actual_folder = std::path::Path::new(&new_rel)
                                        .parent()
                                        .map(|p| p.to_string_lossy().to_string())
                                        .unwrap_or_default();

                                    match placement::detect_correction_from_frontmatter(
                                        &content,
                                        &actual_folder,
                                    ) {
                                        Some(correction) => {
                                            tracing::info!(
                                                file = %new_rel,
                                                suggested = %correction.suggested_folder,
                                                actual = %correction.actual_folder,
                                                "placement correction detected"
                                            );

                                            // Compute mean vector from file chunks
                                            if let Ok(Some(file)) = store_guard.get_file(&new_rel)
                                                && let Ok(vectors) =
                                                    store_guard.get_chunk_vectors_for_file(file.id)
                                                && !vectors.is_empty()
                                            {
                                                let dim = vectors[0].len();
                                                let mut mean = vec![0.0f32; dim];
                                                for v in &vectors {
                                                    for (i, val) in v.iter().enumerate() {
                                                        mean[i] += val;
                                                    }
                                                }
                                                let n = vectors.len() as f32;
                                                for val in &mut mean {
                                                    *val /= n;
                                                }

                                                // Adjust centroids: boost actual, decay suggested
                                                if let Err(e) = store_guard.adjust_folder_centroid(
                                                    &correction.actual_folder,
                                                    &mean,
                                                    true,
                                                ) {
                                                    tracing::warn!(error = %e, "failed to adjust actual folder centroid");
                                                }
                                                if let Err(e) = store_guard.adjust_folder_centroid(
                                                    &correction.suggested_folder,
                                                    &mean,
                                                    false,
                                                ) {
                                                    tracing::warn!(error = %e, "failed to adjust suggested folder centroid");
                                                }
                                            }

                                            // Log the correction
                                            if let Err(e) = store_guard.insert_placement_correction(
                                                &new_rel,
                                                &correction.suggested_folder,
                                                &correction.actual_folder,
                                            ) {
                                                tracing::warn!(error = %e, "failed to log placement correction");
                                            }

                                            // Signal that frontmatter strip is needed (done outside lock)
                                            let stripped =
                                                placement::strip_placement_frontmatter(&content);
                                            if stripped != content {
                                                Some(stripped)
                                            } else {
                                                None
                                            }
                                        }
                                        None => {
                                            // Check if it's a confirmation (suggested == actual) — just strip
                                            let has_suggested =
                                                content.contains("suggested_folder:");
                                            if has_suggested {
                                                let stripped =
                                                    placement::strip_placement_frontmatter(
                                                        &content,
                                                    );
                                                if stripped != content {
                                                    Some(stripped)
                                                } else {
                                                    None
                                                }
                                            } else {
                                                None
                                            }
                                        }
                                    }
                                } else {
                                    None
                                }
                            }
                            Err(e) => {
                                tracing::warn!(from = %old_rel, to = %new_rel, error = %e, "failed to rename file");
                                None
                            }
                        }
                    }; // store_guard dropped here

                    // Phase 2: Frontmatter file I/O without store lock.
                    // The write triggers a Changed event that gets re-indexed anyway.
                    if let Some(stripped) = needs_frontmatter_strip {
                        let tmp = to.with_extension("md.tmp");
                        if let Err(e) =
                            std::fs::write(&tmp, &stripped).and_then(|_| std::fs::rename(&tmp, to))
                        {
                            tracing::warn!(error = %e, "failed to strip placement frontmatter");
                            let _ = std::fs::remove_file(&tmp);
                        }
                    }
                }

                WatchEvent::FullRescan => {
                    // FullRescan: holds both locks for the entire rescan duration.
                    // This blocks MCP tool calls but is acceptable since FullRescan
                    // is rare (macOS FSEvents buffer overflow). Future optimization:
                    // process files one-at-a-time with per-file lock release.
                    tracing::info!("performing full rescan");
                    let store_guard = store.lock().await;
                    let mut embedder_guard = embedder.lock().await;
                    match indexer::run_index_shared(
                        &vault_path,
                        &config,
                        &store_guard,
                        &mut *embedder_guard,
                        false,
                        profile.as_ref().as_ref(),
                    ) {
                        Ok(result) => {
                            tracing::info!(
                                new = result.new_files,
                                updated = result.updated_files,
                                deleted = result.deleted_files,
                                chunks = result.total_chunks,
                                duration_secs = result.duration.as_secs_f64(),
                                "full rescan complete"
                            );
                            had_full_rescan = true;
                        }
                        Err(e) => {
                            tracing::warn!(error = %e, "full rescan failed");
                        }
                    }
                    drop(embedder_guard);
                    drop(store_guard);
                }
            }
        }

        // Pass 2: edge rebuild for affected files (skip if full rescan already rebuilt everything)
        if !had_full_rescan && !affected_file_ids.is_empty() {
            tracing::info!(
                count = affected_file_ids.len(),
                "rebuilding edges for affected files"
            );
            let store_guard = store.lock().await;
            for file_id in &affected_file_ids {
                // Delete old edges first
                if let Err(e) = store_guard.delete_edges_for_file(*file_id) {
                    tracing::warn!(file_id, error = %e, "failed to delete old edges");
                    continue;
                }

                if let Ok(Some(file)) = store_guard.get_file_by_id(*file_id) {
                    let content =
                        std::fs::read_to_string(vault_path.join(&file.path)).unwrap_or_default();
                    if let Err(e) = indexer::build_edges_for_file(&store_guard, *file_id, &content)
                    {
                        tracing::warn!(
                            file_id,
                            path = %file.path,
                            error = %e,
                            "failed to rebuild edges"
                        );
                    }
                }
            }
            drop(store_guard);
        }

        tracing::info!("batch processing complete");
    }

    tracing::info!("Watcher consumer shutting down (channel closed)");
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::MockLlm;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tempfile::TempDir;

    struct CountingEmbedder {
        inner: MockLlm,
        embedded: Arc<AtomicUsize>,
    }

    impl EmbedModel for CountingEmbedder {
        fn embed_batch(&mut self, texts: &[&str]) -> anyhow::Result<Vec<Vec<f32>>> {
            self.embedded.fetch_add(texts.len(), Ordering::SeqCst);
            self.inner.embed_batch(texts)
        }

        fn token_count(&self, text: &str) -> anyhow::Result<usize> {
            self.inner.token_count(text)
        }

        fn dim(&self) -> usize {
            self.inner.dim()
        }
    }

    #[test]
    fn test_is_excluded_honours_nested_folder_pattern() {
        let root = Path::new("/vault");
        let exclude = vec!["team/archive/".to_string()];
        assert!(is_excluded(
            Path::new("/vault/team/archive/a.md"),
            root,
            &exclude
        ));
        assert!(is_excluded(
            Path::new("/vault/team/archive/deep/a.md"),
            root,
            &exclude
        ));
        assert!(!is_excluded(
            Path::new("/vault/team/archive2/x.md"),
            root,
            &exclude
        ));
        assert!(!is_excluded(
            Path::new("/vault/myteam/archive/x.md"),
            root,
            &exclude
        ));
        assert!(!is_excluded(Path::new("/vault/team/a.md"), root, &exclude));
    }

    const NOTE: &str = "---\ndate: 2026-03-25\ncreated_by: agent-a\ntags:\n  - rust\n---\n\n# Note\nSynthetic content for the watcher skip tests.";
    const UNDATED_NOTE: &str = "---\ncreated_by: agent-a\ntags:\n  - rust\n---\n\n# Note\nSynthetic content for the watcher skip tests.";

    struct Harness {
        _tmp: TempDir,
        root: PathBuf,
        store: Arc<Mutex<Store>>,
        embedded: Arc<AtomicUsize>,
        consumer: Option<tokio::task::JoinHandle<()>>,
        tx: Option<mpsc::Sender<Vec<WatchEvent>>>,
    }

    impl Harness {
        fn new() -> Self {
            let tmp = TempDir::new().unwrap();
            let root = tmp.path().to_path_buf();
            let embedded = Arc::new(AtomicUsize::new(0));
            let embedder: Box<dyn EmbedModel + Send> = Box::new(CountingEmbedder {
                inner: MockLlm::new(256),
                embedded: embedded.clone(),
            });
            let store = Arc::new(Mutex::new(Store::open_memory().unwrap()));
            let embedder = Arc::new(Mutex::new(embedder));
            let (tx, rx) = mpsc::channel(1);
            let consumer = tokio::spawn(run_consumer(
                rx,
                store.clone(),
                embedder,
                Arc::new(root.clone()),
                Arc::new(None),
                Config::default(),
                Arc::new(Mutex::new(HashMap::new())),
            ));
            Self {
                _tmp: tmp,
                root,
                store,
                embedded,
                consumer: Some(consumer),
                tx: Some(tx),
            }
        }

        fn write(&self, rel: &str, content: &str) {
            let full = self.root.join(rel);
            std::fs::create_dir_all(full.parent().unwrap()).unwrap();
            std::fs::write(full, content).unwrap();
        }

        async fn changed(&self, rel: &str) {
            let tx = self.tx.as_ref().unwrap();
            tx.send(vec![WatchEvent::Changed(self.root.join(rel))])
                .await
                .unwrap();
            // With capacity 1, the second empty batch is accepted only after the
            // consumer has finished processing the event batch.
            tx.send(vec![]).await.unwrap();
            tx.send(vec![]).await.unwrap();
        }

        fn touch(&self, rel: &str, secs_after_epoch: u64) {
            let file = std::fs::File::options()
                .write(true)
                .open(self.root.join(rel))
                .unwrap();
            file.set_modified(std::time::UNIX_EPOCH + Duration::from_secs(secs_after_epoch))
                .unwrap();
        }

        fn embeds(&self) -> usize {
            self.embedded.load(Ordering::SeqCst)
        }

        async fn finish(mut self) {
            self.tx.take();
            self.consumer.take().unwrap().await.unwrap();
        }
    }

    #[tokio::test]
    async fn unchanged_hash_event_skips_reembedding_and_refreshes_mtime() {
        let h = Harness::new();
        h.write("note.md", NOTE);
        h.changed("note.md").await;
        let first = h.embeds();
        assert!(first > 0);

        h.touch("note.md", 1_700_000_000);
        h.changed("note.md").await;

        assert_eq!(h.embeds(), first);
        let record = h.store.lock().await.get_file("note.md").unwrap().unwrap();
        assert_eq!(record.mtime, 1_700_000_000);

        h.changed("note.md").await;
        assert_eq!(h.embeds(), first);
        h.finish().await;
    }

    #[tokio::test]
    async fn skipped_file_still_gets_edges_rebuilt() {
        let h = Harness::new();
        h.write("a.md", "# A\nLinks to [[b]] which does not exist yet.");
        h.changed("a.md").await;
        h.write("b.md", "# B\nTarget note for the edge rebuild test.");
        h.changed("b.md").await;
        let embeds = h.embeds();

        let (a_id, b_id) = {
            let store = h.store.lock().await;
            let a = store.get_file("a.md").unwrap().unwrap().id;
            let b = store.get_file("b.md").unwrap().unwrap().id;
            assert!(
                !store
                    .get_outgoing(a, None)
                    .unwrap()
                    .iter()
                    .any(|(to, _)| *to == b)
            );
            (a, b)
        };

        h.touch("a.md", 1_700_000_000);
        h.changed("a.md").await;

        assert_eq!(h.embeds(), embeds);
        let store = h.store.lock().await;
        assert!(
            store
                .get_outgoing(a_id, None)
                .unwrap()
                .iter()
                .any(|(to, _)| *to == b_id)
        );
        drop(store);
        h.finish().await;
    }

    #[tokio::test]
    async fn changed_content_is_reindexed() {
        let h = Harness::new();
        h.write("note.md", NOTE);
        h.changed("note.md").await;
        let first = h.embeds();

        h.write("note.md", &format!("{NOTE}\nMore synthetic text."));
        h.changed("note.md").await;

        assert!(h.embeds() > first);
        h.finish().await;
    }

    #[tokio::test]
    async fn hash_equal_bare_record_is_still_reindexed() {
        let h = Harness::new();
        h.write("note.md", NOTE);
        h.changed("note.md").await;
        let first = h.embeds();

        {
            let store = h.store.lock().await;
            let record = store.get_file("note.md").unwrap().unwrap();
            store
                .insert_file(
                    "note.md",
                    &record.content_hash,
                    record.mtime,
                    &[],
                    record.docid.as_deref().unwrap(),
                    None,
                    None,
                )
                .unwrap();
        }
        h.changed("note.md").await;

        assert!(h.embeds() > first);
        let store = h.store.lock().await;
        let record = store.get_file("note.md").unwrap().unwrap();
        assert_eq!(record.tags, vec!["rust".to_string()]);
        assert_eq!(record.created_by.as_deref(), Some("agent-a"));
        drop(store);
        h.finish().await;
    }

    #[tokio::test]
    async fn round_trip_move_leaving_bare_record_is_reindexed() {
        let h = Harness::new();
        h.write("Notes/note.md", UNDATED_NOTE);
        h.changed("Notes/note.md").await;
        let first = h.embeds();
        let stamped = h
            .store
            .lock()
            .await
            .get_file("Notes/note.md")
            .unwrap()
            .unwrap();

        {
            let store = h.store.lock().await;
            crate::writer::move_note("Notes/note.md", "Projects", &store, &h.root).unwrap();
            crate::writer::move_note("Projects/note.md", "Notes", &store, &h.root).unwrap();
            let bare = store.get_file("Notes/note.md").unwrap().unwrap();
            assert_eq!(bare.id, stamped.id);
            assert!(store.get_vector_ids_for_file(bare.id).unwrap().is_empty());
        }
        h.changed("Notes/note.md").await;

        assert!(h.embeds() > first);
        let store = h.store.lock().await;
        let record = store.get_file("Notes/note.md").unwrap().unwrap();
        assert!(!store.get_vector_ids_for_file(record.id).unwrap().is_empty());
        drop(store);
        h.finish().await;
    }

    #[tokio::test]
    async fn moved_note_with_matching_hash_is_reindexed() {
        let h = Harness::new();
        h.write("Notes/note.md", NOTE);
        h.changed("Notes/note.md").await;
        let first = h.embeds();

        {
            let store = h.store.lock().await;
            crate::writer::move_note("Notes/note.md", "Projects", &store, &h.root).unwrap();
            let bare = store.get_file("Projects/note.md").unwrap().unwrap();
            assert!(store.get_vector_ids_for_file(bare.id).unwrap().is_empty());
        }
        h.changed("Projects/note.md").await;

        assert!(h.embeds() > first);
        let store = h.store.lock().await;
        let record = store.get_file("Projects/note.md").unwrap().unwrap();
        assert!(!store.get_vector_ids_for_file(record.id).unwrap().is_empty());
        drop(store);
        h.finish().await;
    }
}
