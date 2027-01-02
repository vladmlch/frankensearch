use std::fs::{self, OpenOptions};
use std::io::{Read, Seek, Write};
use std::path::{Path, PathBuf};

use frankensearch_core::{SearchError, SearchResult};
use half::f16;
use tracing::{debug, warn};

use crate::simd::clamp_finite_f32_for_f16;
use crate::{FsviAdmissionError, Quantization, snapshot_parent_or_current};

use super::{
    BATCH_MAGIC, WAL_HEADER_SIZE, WAL_MAGIC, WAL_VERSION, WalEntry, crc32_of, wal_corrupted,
};

// ─── WAL reading ────────────────────────────────────────────────────────────

/// Load all valid WAL entries from disk.
///
/// Partially-written batches (crash recovery) are silently discarded.
/// Returns an empty vec if the WAL file does not exist.
struct LegacyWalHeader {
    dimension: usize,
    quantization: Quantization,
    generation: u8,
    reserved_zero: bool,
}

impl LegacyWalHeader {
    const fn retired_by(&self, main: u8) -> bool {
        self.generation != 0 && self.generation == main && self.dimension != 0 && self.reserved_zero
    }

    fn check_layout(
        &self,
        path: &Path,
        dimension: usize,
        quantization: Quantization,
    ) -> SearchResult<()> {
        if self.dimension != dimension {
            return Err(wal_corrupted(
                path,
                format!(
                    "dimension mismatch: expected {dimension}, got {}",
                    self.dimension
                ),
            ));
        }
        if self.quantization != quantization {
            return Err(wal_corrupted(path, "quantization mismatch"));
        }
        Ok(())
    }
}

fn other_wal_version(bytes: &[u8]) -> Option<u16> {
    let prefix = bytes.first_chunk::<6>()?;
    let version = u16::from_le_bytes([prefix[4], prefix[5]]);
    (prefix.starts_with(&WAL_MAGIC) && version != WAL_VERSION).then_some(version)
}

fn legacy_header_crc_matches(header: &[u8; WAL_HEADER_SIZE]) -> bool {
    header[16..] == crc32_of(&header[..16]).to_le_bytes()
}

fn open_wal_regular_file(path: &Path, options: &mut OpenOptions) -> std::io::Result<fs::File> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options
            .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_NONBLOCK | libc::O_NOCTTY);
    }
    let file = options.open(path)?;
    if !file.metadata()?.is_file() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "WAL path is not a regular file",
        ));
    }
    Ok(file)
}

fn locked_wal_file_is_selected(file: &fs::File, path: &Path) -> std::io::Result<bool> {
    let opened = crate::stable_file_identity(&file.metadata()?);
    let selected = crate::stable_file_identity(&fs::symlink_metadata(path)?);
    #[cfg(unix)]
    {
        Ok(opened.device == selected.device && opened.inode == selected.inode)
    }
    #[cfg(not(unix))]
    {
        Ok(opened.size == selected.size
            && crate::file_identity::is_same_file(path, path).unwrap_or(true))
    }
}

fn read_legacy_wal_header(
    path: &Path,
    file: &mut fs::File,
) -> SearchResult<Option<LegacyWalHeader>> {
    let mut prefix = Vec::with_capacity(WAL_HEADER_SIZE);
    Read::by_ref(file)
        .take(WAL_HEADER_SIZE as u64)
        .read_to_end(&mut prefix)?;
    if let Some(version) = other_wal_version(&prefix) {
        return Err(wal_corrupted(
            path,
            format!("version mismatch: expected {WAL_VERSION}, got {version}"),
        ));
    }
    let Some(header) = prefix.first_chunk::<WAL_HEADER_SIZE>() else {
        warn!(path = %path.display(), len = prefix.len(), "WAL file too small, ignoring");
        return Ok(None);
    };
    if header[..4] != WAL_MAGIC {
        return Err(wal_corrupted(path, "bad magic bytes"));
    }
    if !legacy_header_crc_matches(header) {
        return Err(wal_corrupted(path, "header CRC mismatch"));
    }
    let dimension = u32::from_le_bytes([header[6], header[7], header[8], header[9]]) as usize;
    let parsed = LegacyWalHeader {
        dimension,
        quantization: Quantization::from_wire(header[10], path)?,
        generation: header[11],
        reserved_zero: header[12..16] == [0; 4],
    };
    Ok(Some(parsed))
}

fn open_legacy_wal(path: &Path) -> SearchResult<Option<(fs::File, LegacyWalHeader)>> {
    let mut file = match open_wal_regular_file(path, OpenOptions::new().read(true)) {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    Ok(read_legacy_wal_header(path, &mut file)?.map(|header| (file, header)))
}

fn read_wal_contents_from_file(
    path: &Path,
    file: &mut fs::File,
    expected_dimension: usize,
    quantization: Quantization,
    main_generation: Option<u8>,
) -> SearchResult<(Vec<WalEntry>, u8, u64)> {
    let Some(header) = read_legacy_wal_header(path, file)? else {
        return Ok((Vec::new(), 0, 0));
    };
    let compaction_gen = header.generation;
    // The predecessor's nonzero bound WAL carries the successor's main
    // generation. Retire it even when the successor changes vector layout.
    // An unbound legacy WAL cannot establish ownership this way.
    if main_generation.is_some_and(|main| header.retired_by(main)) {
        return Ok((Vec::new(), compaction_gen, WAL_HEADER_SIZE as u64));
    }
    header.check_layout(path, expected_dimension, quantization)?;
    let dimension = header.dimension;
    let mut data = Vec::new();
    file.read_to_end(&mut data)?;
    let mut entries = Vec::new();
    let mut cursor = 0;
    let vector_bytes = dimension * quantization.bytes_per_element();

    while cursor + 8 <= data.len() {
        if let Ok((batch_entries, batch_len)) =
            parse_batch(&data[cursor..], dimension, vector_bytes, quantization)
        {
            entries.extend(batch_entries);
            cursor += batch_len;
        } else {
            warn!(
                path = %path.display(),
                offset = WAL_HEADER_SIZE + cursor,
                entries_recovered = entries.len(),
                "WAL batch corrupt or truncated, discarding remainder"
            );
            break;
        }
    }

    debug!(path = %path.display(), entries = entries.len(), "loaded WAL entries");
    Ok((entries, compaction_gen, (WAL_HEADER_SIZE + cursor) as u64))
}

fn read_wal_contents(
    path: &Path,
    expected_dimension: usize,
    quantization: Quantization,
    main_generation: Option<u8>,
) -> SearchResult<(Vec<WalEntry>, u8, u64)> {
    let Some((mut file, _header)) = open_legacy_wal(path)? else {
        return Ok((Vec::new(), 0, 0));
    };
    file.rewind()?;
    read_wal_contents_from_file(
        path,
        &mut file,
        expected_dimension,
        quantization,
        main_generation,
    )
}

pub(super) fn read_wal(
    path: &Path,
    expected_dimension: usize,
    quantization: Quantization,
) -> SearchResult<(Vec<WalEntry>, u8, u64)> {
    read_wal_contents(path, expected_dimension, quantization, None)
}

pub(super) fn read_wal_noatime(
    path: &Path,
    expected_dimension: usize,
    quantization: Quantization,
) -> Result<(Vec<WalEntry>, u8, u64), FsviAdmissionError> {
    read_wal_noatime_impl(path, expected_dimension, quantization, None)
}

pub(super) fn read_index_wal_noatime(
    path: &Path,
    expected_dimension: usize,
    quantization: Quantization,
    main_generation: u8,
) -> Result<(Vec<WalEntry>, u8, u64), FsviAdmissionError> {
    read_wal_noatime_impl(
        path,
        expected_dimension,
        quantization,
        Some(main_generation),
    )
}

fn read_wal_noatime_impl(
    path: &Path,
    expected_dimension: usize,
    quantization: Quantization,
    main_generation: Option<u8>,
) -> Result<(Vec<WalEntry>, u8, u64), FsviAdmissionError> {
    if !path.exists() {
        return Ok((Vec::new(), 0, 0));
    }
    let mut file = crate::open_readonly_noatime_nofollow(path)?;
    read_wal_contents_from_file(
        path,
        &mut file,
        expected_dimension,
        quantization,
        main_generation,
    )
    .map_err(FsviAdmissionError::Index)
}

/// A stale WAL beside an empty seed can have exactly the generation that
/// the successor would adopt. Preserve it before publishing, while holding
/// the caller's publication context. Never move a live seed WAL or an alias.
pub(super) fn quarantine_seed_collision(
    path: &Path,
    seed: &crate::VectorMetadata,
    successor: &crate::VectorMetadata,
) -> SearchResult<()> {
    // An empty rebuild or a change of vector space is not a bootstrap.
    // The caller still checks every surviving WAL before installation.
    if seed.record_count != 0
        || successor.record_count == 0
        || successor.dimension != seed.dimension
        || successor.quantization != seed.quantization
        || successor.embedder_id != seed.embedder_id
        || (!seed.embedder_revision.is_empty()
            && successor.embedder_revision != seed.embedder_revision)
    {
        return Ok(());
    }
    let mut file = match open_wal_regular_file(path, OpenOptions::new().read(true)) {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::InvalidInput => {
            return Err(wal_corrupted(
                path,
                "seed WAL is aliased or no longer selected",
            ));
        }
        #[cfg(unix)]
        Err(error) if error.raw_os_error() == Some(libc::ELOOP) => {
            return Err(wal_corrupted(
                path,
                "seed WAL is aliased or no longer selected",
            ));
        }
        Err(error) => return Err(error.into()),
    };
    let Some(header) = read_legacy_wal_header(path, &mut file)? else {
        return Ok(());
    };
    if !header.reserved_zero
        || !super::generation_is_stale(seed.compaction_gen, header.generation)
        || super::generation_is_stale(successor.compaction_gen, header.generation)
    {
        return Ok(());
    }
    header.check_layout(path, seed.dimension, seed.quantization)?;
    let mut live = acquire_wal_writer_lock(path, file)?;
    // Re-read through the locked descriptor. A second handle can select
    // another file, or be unable to read through an exclusive lock.
    live.file.rewind()?;
    let Some(confirmed) = read_legacy_wal_header(path, &mut live.file)? else {
        return Err(wal_corrupted(path, "seed WAL truncated before quarantine"));
    };
    if confirmed.generation != header.generation || !confirmed.reserved_zero {
        return Err(wal_corrupted(path, "seed WAL changed before quarantine"));
    }
    confirmed.check_layout(path, seed.dimension, seed.quantization)?;
    // A symlink would preserve only the link. On Unix also reject hard
    // links so another name cannot mutate the quarantined bytes.
    let selected = fs::symlink_metadata(path)?;
    if !selected.is_file()
        || crate::stable_file_identity(&selected).hard_links != 1
        || !locked_wal_file_is_selected(&live.file, path)?
    {
        return Err(wal_corrupted(
            path,
            "seed WAL is aliased or no longer selected",
        ));
    }
    #[cfg(unix)]
    crate::sync_parent_directory(path)?;
    let quarantine = stage_quarantine_path(path, "stale")?;
    fs::rename(path, &quarantine)?;
    drop(live);
    #[cfg(unix)]
    crate::sync_parent_directory(path)?;
    warn!(
        path = %path.display(),
        quarantine = %quarantine.display(),
        "preserved stale seed WAL"
    );
    Ok(())
}

/// Check the exact header that would survive a crash between the main rename
/// and WAL cleanup.
pub(super) fn check_replacement_wal(
    path: &Path,
    successor: &crate::VectorMetadata,
) -> SearchResult<()> {
    let Some((_file, header)) = open_legacy_wal(path)? else {
        return Ok(());
    };
    if !super::generation_is_stale(successor.compaction_gen, header.generation) {
        return Err(SearchError::InvalidConfig {
            field: "replacement_path".to_owned(),
            value: path.display().to_string(),
            reason: "the existing WAL would become active in the replacement generation".to_owned(),
        });
    }
    if !header.retired_by(successor.compaction_gen) {
        header.check_layout(path, successor.dimension, successor.quantization)?;
    }
    Ok(())
}

/// Observe the WAL of a selected legacy main. Single-writer admission can
/// quarantine a torn v1 header; read-only and group admission preserve it.
pub(super) fn read_index_wal(
    path: &Path,
    expected_dimension: usize,
    quantization: Quantization,
    main_generation: u8,
    recover_torn_header: bool,
) -> SearchResult<(Vec<WalEntry>, u8, u64)> {
    match read_wal_contents(
        path,
        expected_dimension,
        quantization,
        Some(main_generation),
    ) {
        Ok(loaded) => Ok(loaded),
        Err(error @ SearchError::IndexCorrupted { .. }) if recover_torn_header => {
            quarantine_torn_wal_header(path, error)?;
            Ok((Vec::new(), 0, 0))
        }
        Err(error) => Err(error),
    }
}

pub(super) fn read_wal_recovering_torn_header(
    path: &Path,
    expected_dimension: usize,
    quantization: Quantization,
) -> SearchResult<(Vec<WalEntry>, u8, u64)> {
    match read_wal(path, expected_dimension, quantization) {
        Ok(loaded) => Ok(loaded),
        Err(error @ SearchError::IndexCorrupted { .. }) => {
            quarantine_torn_wal_header(path, error)?;
            Ok((Vec::new(), 0, 0))
        }
        Err(error) => Err(error),
    }
}

/// Move a sidecar with an unusable header aside, preserving every byte.
fn quarantine_torn_wal_header(path: &Path, cause: SearchError) -> SearchResult<()> {
    let live = match open_wal_regular_file(path, OpenOptions::new().read(true).write(true)) {
        Ok(file) => file,
        // The sidecar vanished under us; there is nothing left to quarantine
        // and nothing was lost that a fresh append cannot recreate.
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error.into()),
    };
    // Proving no appender is live is what makes moving the pathname safe.
    // Without it this recovery would race a writer mid-batch.
    let mut live = match acquire_wal_writer_lock(path, live) {
        Ok(guard) => guard,
        Err(lock_error) => {
            warn!(
                path = %path.display(),
                %lock_error,
                "torn WAL header cannot be quarantined while another writer holds the sidecar"
            );
            return Err(cause);
        }
    };

    // Recheck the descriptor under the mutation lock. A valid header with
    // a different dimension or quantization is evidence of a mismatch, and
    // later versions use their own checksums. Neither is a torn v1 header.
    let mut header = [0; WAL_HEADER_SIZE];
    let mut read_total = 0usize;
    while read_total < WAL_HEADER_SIZE {
        match live.file.read(&mut header[read_total..]) {
            Ok(0) => break,
            Ok(n) => read_total += n,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(error.into()),
        }
    }
    if other_wal_version(&header[..read_total]).is_some()
        || (read_total == WAL_HEADER_SIZE && legacy_header_crc_matches(&header))
    {
        return Err(cause);
    }
    if !locked_wal_file_is_selected(&live.file, path)? {
        return Err(cause);
    }
    let quarantine = stage_quarantine_path(path, "corrupt")?;
    fs::rename(path, &quarantine)?;
    drop(live);
    #[cfg(unix)]
    crate::sync_parent_directory(path)?;
    warn!(
        path = %path.display(),
        quarantine = %quarantine.display(),
        cause = %cause,
        "WAL header is unusable; sidecar quarantined and the open continues without it"
    );
    Ok(())
}

/// Reserve the first free `<sidecar>.<reason>.<n>` sibling.
///
/// `create_new` is what makes this no-clobber: an earlier quarantine copy is
/// never overwritten, so repeated recoveries accumulate evidence instead of
/// destroying it.
fn stage_quarantine_path(path: &Path, reason: &str) -> SearchResult<PathBuf> {
    let file_name = path
        .file_name()
        .ok_or_else(|| SearchError::InvalidConfig {
            field: "wal.quarantine".to_owned(),
            value: path.display().to_string(),
            reason: "WAL sidecar path has no file name component".to_owned(),
        })?
        .to_owned();
    let directory = snapshot_parent_or_current(path).to_path_buf();
    for attempt in 0..u16::MAX {
        let mut candidate_name = file_name.clone();
        candidate_name.push(format!(".{reason}.{attempt}"));
        let candidate = directory.join(candidate_name);
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(_) => return Ok(candidate),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => (),
            Err(error) => return Err(error.into()),
        }
    }
    Err(SearchError::InvalidConfig {
        field: "wal.quarantine".to_owned(),
        value: path.display().to_string(),
        reason: "every quarantine name for this sidecar is already taken".to_owned(),
    })
}

fn parse_wal_header(
    data: &[u8],
    expected_dimension: usize,
    quantization: Quantization,
    path: &Path,
) -> SearchResult<u8> {
    if let Some(version) = other_wal_version(data) {
        return Err(wal_corrupted(
            path,
            format!("version mismatch: expected {WAL_VERSION}, got {version}"),
        ));
    }
    let Some(header) = data.first_chunk::<WAL_HEADER_SIZE>() else {
        return Err(wal_corrupted(path, "WAL header truncated"));
    };
    if header[..4] != WAL_MAGIC {
        return Err(wal_corrupted(path, "bad magic bytes"));
    }
    if !legacy_header_crc_matches(header) {
        return Err(wal_corrupted(path, "header CRC mismatch"));
    }
    let dimension = u32::from_le_bytes([data[6], data[7], data[8], data[9]]) as usize;
    if dimension == 0 || dimension != expected_dimension {
        return Err(wal_corrupted(
            path,
            format!("dimension mismatch: expected {expected_dimension}, got {dimension}"),
        ));
    }
    let quant_byte = data[10];
    let wal_quant = Quantization::from_wire(quant_byte, path)?;
    if wal_quant != quantization {
        return Err(wal_corrupted(path, "quantization mismatch"));
    }
    let compaction_gen = data[11];
    // reserved: data[12..16]
    Ok(compaction_gen)
}

fn walk_batch<'a>(
    data: &'a [u8],
    vector_bytes: usize,
    mut visit_entry: impl FnMut(&'a [u8], &'a [u8]) -> Result<(), ()>,
) -> Result<usize, ()> {
    if data.len() < 8 {
        return Err(());
    }
    if data[..4] != BATCH_MAGIC {
        return Err(());
    }
    let entry_count = u32::from_le_bytes([data[4], data[5], data[6], data[7]]) as usize;
    let mut cursor: usize = 8;

    for _ in 0..entry_count {
        if cursor.checked_add(2).is_none_or(|end| end > data.len()) {
            return Err(());
        }
        let doc_id_len = u16::from_le_bytes([data[cursor], data[cursor + 1]]) as usize;
        cursor += 2;

        let needed = doc_id_len.checked_add(vector_bytes).ok_or(())?;
        if cursor
            .checked_add(needed)
            .is_none_or(|end| end > data.len())
        {
            return Err(());
        }
        let doc_id_bytes = &data[cursor..cursor + doc_id_len];
        if std::str::from_utf8(doc_id_bytes).is_err() {
            return Err(());
        }
        cursor += doc_id_len;

        let embedding_bytes = &data[cursor..cursor + vector_bytes];
        cursor += vector_bytes;
        visit_entry(doc_id_bytes, embedding_bytes)?;
    }

    // Verify batch CRC.
    if cursor + 4 > data.len() {
        return Err(());
    }
    let stored_crc = u32::from_le_bytes([
        data[cursor],
        data[cursor + 1],
        data[cursor + 2],
        data[cursor + 3],
    ]);
    let computed_crc = crc32_of(&data[..cursor]);
    if stored_crc != computed_crc {
        return Err(());
    }
    cursor += 4;

    Ok(cursor)
}

fn parse_batch(
    data: &[u8],
    dimension: usize,
    vector_bytes: usize,
    quantization: Quantization,
) -> Result<(Vec<WalEntry>, usize), ()> {
    let entry_count = if data.len() >= 8 {
        u32::from_le_bytes([data[4], data[5], data[6], data[7]]) as usize
    } else {
        0
    };
    // Bound capacity to what the data can actually hold (minimum 2 bytes header
    // + vector_bytes per entry) to prevent OOM from malicious entry_count values.
    let min_entry_bytes = 2_usize.saturating_add(vector_bytes).max(1);
    let max_possible = data.len().saturating_sub(8) / min_entry_bytes;
    let mut entries = Vec::with_capacity(entry_count.min(max_possible));
    let batch_len = walk_batch(data, vector_bytes, |doc_id_bytes, embedding_bytes| {
        let doc_id = std::str::from_utf8(doc_id_bytes)
            .map_err(|_| ())?
            .to_owned();
        let embedding = decode_vector(embedding_bytes, dimension, quantization);
        entries.push(WalEntry {
            doc_id_hash: crate::fnv1a_hash(doc_id.as_bytes()),
            doc_id,
            embedding,
        });
        Ok(())
    })?;
    Ok((entries, batch_len))
}

/// Validate a WAL header and every complete batch frame without materializing
/// the entries. Append paths only need the generation and durable prefix length;
/// cloning every document id and embedding for that metadata is quadratic
/// allocation/copying overhead on large sidecars.
fn scan_wal_generation_and_valid_len_bytes(
    data: &[u8],
    path: &Path,
    expected_dimension: usize,
    quantization: Quantization,
) -> SearchResult<(u8, u64)> {
    if data.len() < WAL_HEADER_SIZE {
        return Ok((0, 0));
    }
    let compaction_gen = parse_wal_header(data, expected_dimension, quantization, path)?;
    let vector_bytes = expected_dimension * quantization.bytes_per_element();
    let mut cursor = WAL_HEADER_SIZE;
    while cursor + 8 <= data.len() {
        match walk_batch(&data[cursor..], vector_bytes, |_, _| Ok(())) {
            Ok(batch_len) => cursor += batch_len,
            Err(()) => break,
        }
    }
    Ok((compaction_gen, cursor as u64))
}

pub(super) fn scan_wal_generation_and_valid_len(
    path: &Path,
    expected_dimension: usize,
    quantization: Quantization,
) -> SearchResult<(u8, u64)> {
    if !path.exists() {
        return Ok((0, 0));
    }
    let data = std::fs::read(path)?;
    scan_wal_generation_and_valid_len_bytes(&data, path, expected_dimension, quantization)
}

pub(super) fn decode_vector(
    bytes: &[u8],
    dimension: usize,
    quantization: Quantization,
) -> Vec<f32> {
    let vec = match quantization {
        Quantization::F16 => {
            // SIMD-widen 8 little-endian f16 per 16-byte block
            // (`widen8_f16_bytes`, the same magic-factor widen the f16 dot
            // kernels use — bit-identical to the scalar `f16::to_f32`), then a
            // scalar tail for the last < 8. The last remaining scalar consumer
            // of the vector_at_f32 SIMD-widen route-next (bd-y3hf).
            let f16_bytes = dimension * 2;
            let source = &bytes[..f16_bytes.min(bytes.len())];
            let mut out = Vec::with_capacity(dimension);
            let (blocks, remainder) = source.as_chunks::<16>();
            for arr in blocks {
                out.extend_from_slice(&crate::simd::widen8_f16_bytes(arr).to_array());
            }
            for chunk in remainder.as_chunks::<2>().0 {
                out.push(f16::from_le_bytes(*chunk).to_f32());
            }
            out.truncate(dimension);
            out
        }
        Quantization::F32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .take(dimension)
            .map(|chunk| f32::from_le_bytes(*chunk))
            .collect(),
    };
    debug_assert_eq!(
        Vec::<f32>::len(&vec),
        dimension,
        "decode_vector produced {actual} elements, expected {dimension}",
        actual = Vec::<f32>::len(&vec),
    );
    vec
}

// ─── WAL writing ────────────────────────────────────────────────────────────

pub(super) fn wal_entry_count(entries_len: usize) -> SearchResult<u32> {
    u32::try_from(entries_len).map_err(|_| SearchError::InvalidConfig {
        field: "wal_batch_entries".to_owned(),
        value: entries_len.to_string(),
        reason: "WAL batch entry count exceeds u32 maximum".to_owned(),
    })
}

fn wal_doc_id_len(doc_bytes_len: usize) -> SearchResult<u16> {
    u16::try_from(doc_bytes_len).map_err(|_| SearchError::InvalidConfig {
        field: "doc_id_length".to_owned(),
        value: doc_bytes_len.to_string(),
        reason: format!("document ID length {doc_bytes_len} exceeds WAL u16 limit (65535 bytes)"),
    })
}

fn wal_dimension(dimension: usize) -> SearchResult<u32> {
    u32::try_from(dimension).map_err(|_| SearchError::InvalidConfig {
        field: "dimension".to_owned(),
        value: dimension.to_string(),
        reason: "vector dimension exceeds u32 maximum for WAL header".to_owned(),
    })
}

#[cfg(test)]
thread_local! {
    static NEXT_WRITE_PARTIAL_BYTES: std::cell::RefCell<Option<usize>> =
        const { std::cell::RefCell::new(None) };
    static NEXT_SYNC_FAILURE: std::cell::RefCell<bool> = const { std::cell::RefCell::new(false) };
}

#[cfg(test)]
pub(super) fn fail_next_append_write_after(bytes_before_error: usize) {
    NEXT_WRITE_PARTIAL_BYTES.with(|slot| {
        *slot.borrow_mut() = Some(bytes_before_error);
    });
}

#[cfg(test)]
pub(super) fn fail_next_append_sync() {
    NEXT_SYNC_FAILURE.with(|slot| {
        *slot.borrow_mut() = true;
    });
}

fn write_batch_bytes(file: &mut fs::File, batch: &[u8]) -> std::io::Result<()> {
    #[cfg(test)]
    if let Some(bytes_before_error) = NEXT_WRITE_PARTIAL_BYTES.with(|slot| slot.borrow_mut().take())
    {
        let partial_len = bytes_before_error.min(batch.len());
        if partial_len > 0 {
            file.write_all(&batch[..partial_len])?;
        }
        return Err(std::io::Error::new(
            std::io::ErrorKind::WriteZero,
            "injected partial WAL batch write",
        ));
    }
    file.write_all(batch)
}

fn sync_batch_file(file: &fs::File) -> std::io::Result<()> {
    #[cfg(test)]
    if NEXT_SYNC_FAILURE.with(|slot| std::mem::replace(&mut *slot.borrow_mut(), false)) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::WriteZero,
            "injected WAL batch sync failure",
        ));
    }
    file.sync_all()
}

fn rollback_failed_append(
    file: &fs::File,
    pre_append_len: u64,
    wal_path: &Path,
    append_error: std::io::Error,
) -> SearchError {
    if let Err(rollback_error) = file.set_len(pre_append_len).and_then(|()| file.sync_all()) {
        return SearchError::InvalidConfig {
            field: "wal.append_rollback".to_owned(),
            value: wal_path.display().to_string(),
            reason: format!(
                "WAL append failed ({append_error}); rollback to byte {pre_append_len} failed ({rollback_error})"
            ),
        };
    }
    append_error.into()
}

fn validate_live_main_guard(
    live_main_guard: Option<&dyn Fn() -> SearchResult<()>>,
) -> SearchResult<()> {
    if let Some(validate) = live_main_guard {
        validate()?;
    }
    Ok(())
}

fn remove_unusable_fresh_wal(writer: WalWriterLock, wal_path: &Path) {
    #[cfg(unix)]
    {
        match fs::remove_file(wal_path) {
            Ok(()) => {
                let _ = crate::sync_parent_directory(wal_path);
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => warn!(
                path = %wal_path.display(),
                %error,
                "stale WAL append refusal could not remove its fresh sidecar"
            ),
        }
        drop(writer);
    }
    #[cfg(not(unix))]
    {
        drop(writer);
        if let Err(error) = fs::remove_file(wal_path)
            && error.kind() != std::io::ErrorKind::NotFound
        {
            warn!(
                path = %wal_path.display(),
                %error,
                "stale WAL append refusal could not remove its fresh sidecar"
            );
        }
    }
}

fn rollback_stale_guarded_append(
    file: &fs::File,
    pre_append_len: u64,
    wal_path: &Path,
    guard_error: SearchError,
) -> SearchError {
    if let Err(rollback_error) = file.set_len(pre_append_len).and_then(|()| file.sync_all()) {
        return SearchError::InvalidConfig {
            field: "wal.compaction_gen".to_owned(),
            value: wal_path.display().to_string(),
            reason: format!(
                "live main-file validation failed after a WAL append; rollback to byte {pre_append_len} failed ({rollback_error})"
            ),
        };
    }
    guard_error
}

/// Append a batch of entries to the WAL file.
///
/// If the WAL file does not exist, a header is written first.
/// The batch is CRC32-protected so partial writes are detectable.
pub(super) fn append_wal_batch(
    wal_path: &Path,
    entries: &[WalEntry],
    dimension: usize,
    quantization: Quantization,
    compaction_gen: u8,
    fsync: bool,
) -> SearchResult<()> {
    append_wal_batch_impl(
        wal_path,
        entries,
        dimension,
        quantization,
        compaction_gen,
        fsync,
        None,
    )
}

/// Append through a caller-owned witness that the live main file still belongs
/// to the generation held by this handle. The witness is checked before the
/// sidecar is touched, again under the WAL writer lock before initialization or
/// append-offset resolution, and once more before success is returned.
pub(super) fn append_wal_batch_with_live_main_guard(
    wal_path: &Path,
    entries: &[WalEntry],
    dimension: usize,
    quantization: Quantization,
    compaction_gen: u8,
    fsync: bool,
    live_main_guard: &dyn Fn() -> SearchResult<()>,
) -> SearchResult<()> {
    append_wal_batch_impl(
        wal_path,
        entries,
        dimension,
        quantization,
        compaction_gen,
        fsync,
        Some(live_main_guard),
    )
}

#[allow(clippy::too_many_lines)]
fn append_wal_batch_impl(
    wal_path: &Path,
    entries: &[WalEntry],
    dimension: usize,
    quantization: Quantization,
    compaction_gen: u8,
    fsync: bool,
    live_main_guard: Option<&dyn Fn() -> SearchResult<()>>,
) -> SearchResult<()> {
    validate_live_main_guard(live_main_guard)?;

    // Try to create a new WAL file atomically. If successful, we are the creator
    // and responsible for writing the header.
    let created = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(wal_path);

    let mut created_fresh = false;
    let mut writer = match created {
        Ok(file) => {
            let mut writer = acquire_wal_writer_lock(wal_path, file)?;
            created_fresh = true;
            if let Err(error) = validate_live_main_guard(live_main_guard) {
                remove_unusable_fresh_wal(writer, wal_path);
                return Err(error);
            }
            write_wal_header(&mut writer.file, dimension, quantization, compaction_gen)?;
            writer
        }
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
            // File exists — open in write mode (not append) so we can
            // seek and truncate in-place without releasing the handle.
            //
            // We use .create(true) here to handle the TOCTOU race where the file
            // is deleted by another process (e.g. compaction) between our
            // create_new check above and this open. If that happens, we create
            // a new empty file, which `existing_len` check below will catch
            // and initialize with a header.
            let file = open_wal_regular_file(
                wal_path,
                OpenOptions::new()
                    .read(true)
                    .write(true)
                    .create(true)
                    .truncate(false),
            )?;
            // Before any length is observed or offset resolved: a second
            // appender that reads the end offset concurrently would clobber
            // this batch, and the refusal must happen before a single byte
            // of this one is written.
            let mut writer = acquire_wal_writer_lock(wal_path, file)?;
            if !locked_wal_file_is_selected(&writer.file, wal_path)? {
                return Err(SearchError::Io(std::io::Error::other(format!(
                    "WAL sidecar replaced before lock acquisition: {}",
                    wal_path.display()
                ))));
            }
            let existing_len = writer.file.metadata()?.len();
            if let Err(error) = validate_live_main_guard(live_main_guard) {
                if existing_len == 0 {
                    remove_unusable_fresh_wal(writer, wal_path);
                }
                return Err(error);
            }
            if existing_len < WAL_HEADER_SIZE as u64 {
                // Empty or truncated file — the creator likely crashed before
                // flushing the header. Truncate in-place and write a fresh
                // header. We keep the file handle open to avoid a TOCTOU race
                // where a concurrent writer could land valid data between a
                // drop and a reopen-with-truncate.
                warn!(
                    path = %wal_path.display(),
                    existing_len,
                    "WAL file smaller than header; truncating and writing fresh header"
                );
                writer.file.set_len(0)?;
                writer.file.seek(std::io::SeekFrom::Start(0))?;
                write_wal_header(&mut writer.file, dimension, quantization, compaction_gen)?;
                // `.create(true)` above may have re-created a dirent that a
                // concurrent delete removed after our `create_new` failed, or
                // repaired one a crashed creator never durably linked; either
                // way the dirent needs the same parent sync as a fresh create.
                created_fresh = true;
            } else {
                writer.file.seek(std::io::SeekFrom::Start(0))?;
                let mut existing_bytes = Vec::new();
                writer.file.read_to_end(&mut existing_bytes)?;
                let (existing_generation, valid_len) = scan_wal_generation_and_valid_len_bytes(
                    &existing_bytes,
                    wal_path,
                    dimension,
                    quantization,
                )?;
                if existing_generation != compaction_gen {
                    return Err(SearchError::InvalidConfig {
                        field: "wal.compaction_gen".to_owned(),
                        value: wal_path.display().to_string(),
                        reason: format!(
                            "existing WAL generation {existing_generation} does not match the requesting generation {compaction_gen}; refusing to append across an index replacement"
                        ),
                    });
                }
                if valid_len < existing_len {
                    warn!(
                        path = %wal_path.display(),
                        existing_len,
                        valid_len,
                        "truncating corrupt WAL trailer before append"
                    );
                    writer.file.set_len(valid_len)?;
                    writer.file.sync_all()?;
                }
                writer.file.seek(std::io::SeekFrom::Start(valid_len))?;
            }
            writer
        }
        Err(error) => return Err(error.into()),
    };

    let pre_append_len = writer.file.stream_position()?;

    // Build batch bytes.
    let mut batch = Vec::new();
    batch.extend_from_slice(&BATCH_MAGIC);
    let entry_count = wal_entry_count(entries.len())?;
    batch.extend_from_slice(&entry_count.to_le_bytes());

    for entry in entries {
        let doc_bytes = entry.doc_id.as_bytes();
        let doc_id_len = wal_doc_id_len(doc_bytes.len())?;
        batch.extend_from_slice(&doc_id_len.to_le_bytes());
        batch.extend_from_slice(doc_bytes);
        encode_vector(&mut batch, &entry.embedding, quantization);
    }

    let crc = crc32_of(&batch);
    batch.extend_from_slice(&crc.to_le_bytes());

    if let Err(error) = write_batch_bytes(&mut writer.file, &batch) {
        return Err(rollback_failed_append(
            &writer.file,
            pre_append_len,
            wal_path,
            error,
        ));
    }

    if fsync {
        if let Err(error) = sync_batch_file(&writer.file) {
            return Err(rollback_failed_append(
                &writer.file,
                pre_append_len,
                wal_path,
                error,
            ));
        }
        if created_fresh {
            // A durable first append also needs the CREATE dirent persisted:
            // file fsync alone does not guarantee the new sidecar survives a
            // crash on every filesystem, and a vanished sidecar silently
            // loses every acknowledged append.
            #[cfg(unix)]
            crate::sync_parent_directory(wal_path)?;
        }
    }

    if let Err(error) = validate_live_main_guard(live_main_guard) {
        if created_fresh {
            remove_unusable_fresh_wal(writer, wal_path);
            return Err(error);
        }
        return Err(rollback_stale_guarded_append(
            &writer.file,
            pre_append_len,
            wal_path,
            error,
        ));
    }

    debug!(
        path = %wal_path.display(),
        batch_entries = entries.len(),
        batch_bytes = batch.len(),
        "appended WAL batch"
    );
    Ok(())
}

pub(super) fn write_wal_header(
    writer: &mut impl Write,
    dimension: usize,
    quantization: Quantization,
    compaction_gen: u8,
) -> SearchResult<()> {
    let mut header = Vec::with_capacity(WAL_HEADER_SIZE);
    header.extend_from_slice(&WAL_MAGIC);
    header.extend_from_slice(&WAL_VERSION.to_le_bytes());
    let dim_u32 = wal_dimension(dimension)?;
    header.extend_from_slice(&dim_u32.to_le_bytes());
    #[allow(clippy::cast_possible_truncation)]
    header.push(quantization as u8);
    header.push(compaction_gen);
    header.extend_from_slice(&[0u8; 4]); // reserved
    let crc = crc32_of(&header);
    header.extend_from_slice(&crc.to_le_bytes());
    writer.write_all(&header)?;
    Ok(())
}

pub(super) fn encode_vector(buf: &mut Vec<u8>, embedding: &[f32], quantization: Quantization) {
    match quantization {
        Quantization::F16 => {
            for &val in embedding {
                buf.extend_from_slice(&f16::from_f32(clamp_finite_f32_for_f16(val)).to_le_bytes());
            }
        }
        Quantization::F32 => {
            for &val in embedding {
                buf.extend_from_slice(&val.to_le_bytes());
            }
        }
    }
}

/// Remove the WAL sidecar file.
pub(super) fn remove_wal(path: &Path) -> SearchResult<()> {
    if path.exists() {
        std::fs::remove_file(path)?;
    }
    Ok(())
}

fn wal_writer_lock_error(path: &Path, error: &dyn std::fmt::Display) -> SearchError {
    SearchError::InvalidConfig {
        field: "wal.writer_lock".to_owned(),
        value: path.display().to_string(),
        reason: format!(
            "cannot acquire the exclusive WAL writer lock: {error}; this sidecar is \
             single-writer, so the appender that holds it must finish or exit first"
        ),
    }
}

/// Take the sidecar's exclusive advisory lock for the duration of a mutation.
///
/// The lock must be held BEFORE the append offset is resolved. Two appenders
/// that each resolve `SeekFrom::End(0)` independently derive the same offset
/// and the second `write_all` lands on top of the first batch, so an
/// acknowledged append disappears. Serializing after the seek would not help:
/// the lost update is decided by when the offset is read, not by when the
/// bytes are written.
///
/// This is the same retained-descriptor idiom the FSVI main file uses
/// (`fsvi.map_lock`, bd-x06p5); it arbitrates cooperating writers and makes
/// no claim about a process that ignores the lock entirely.
pub(super) fn acquire_wal_writer_lock(path: &Path, file: fs::File) -> SearchResult<WalWriterLock> {
    file.try_lock()
        .map_err(|error| wal_writer_lock_error(path, &error))?;
    Ok(WalWriterLock {
        file,
        creator_pid: std::process::id(),
    })
}

/// Own the locked file through every mutation and error exit. Closing a file
/// alone does not release its open-description lock while an inherited or
/// duplicated descriptor remains alive. A child must only close its copy;
/// explicitly unlocking there would also release the creator's lock.
pub(super) struct WalWriterLock {
    pub(super) file: fs::File,
    pub(super) creator_pid: u32,
}

impl Drop for WalWriterLock {
    fn drop(&mut self) {
        if self.creator_pid == std::process::id()
            && let Err(error) = self.file.unlock()
        {
            warn!(%error, "WAL writer explicit unlock failed; closing its descriptor");
        }
    }
}
