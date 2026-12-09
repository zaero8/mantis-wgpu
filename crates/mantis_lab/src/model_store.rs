use std::{
    fmt,
    fs::{self, File, OpenOptions},
    io::{self, Read, Write},
    path::{Path, PathBuf},
    str::FromStr,
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

// All versions store the 513x257, 8192-neuron depth readout.
const MAGIC_V1: &[u8; 8] = b"MANTIS\0\x01";
const MAGIC_V2: &[u8; 8] = b"MANTIS\0\x02";
const MAGIC_V3: &[u8; 8] = b"MANTIS\0\x03";
const MAX_RECIPE_BYTES: usize = 4096;
pub const BASELINE: &str = "baseline";
const MAX_NAME: usize = 48;
const MAX_DELTA_DEPTH: u8 = 8;
static TEMP_SEQUENCE: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Encoding {
    Full,
    Delta,
}

impl fmt::Display for Encoding {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        out.write_str(match self { Self::Full => "full", Self::Delta => "delta" })
    }
}

impl FromStr for Encoding {
    type Err = io::Error;

    fn from_str(value: &str) -> io::Result<Self> {
        match value {
            "full" => Ok(Self::Full),
            "delta" => Ok(Self::Delta),
            _ => Err(invalid("checkpoint format must be full or delta")),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Id {
    pub name: String,
    pub revision: u64,
}

impl fmt::Display for Id {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(out, "{}@{}", self.name, self.revision)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Progress {
    pub episodes: u64,
    pub updates: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrainingArena {
    Calibration,
    Hall,
    MovingHall,
}

impl fmt::Display for TrainingArena {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        out.write_str(match self {
            Self::Calibration => "calibration",
            Self::Hall => "hall",
            Self::MovingHall => "hall-moving",
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResumeState {
    pub arena: TrainingArena,
    pub learning_rate: f32,
    pub next_probe: Option<u64>,
}

impl ResumeState {
    fn encode(self, bytes: &mut Vec<u8>) -> io::Result<()> {
        if !crate::lif::valid_learning_rate(self.learning_rate) {
            return Err(invalid("invalid checkpoint learning rate"));
        }
        let (tag, cursor) = match (self.arena, self.next_probe) {
            (TrainingArena::Calibration, None) => (0, 0),
            (TrainingArena::Hall, Some(cursor)) => (1, cursor),
            (TrainingArena::MovingHall, Some(cursor)) => (2, cursor),
            _ => return Err(invalid("invalid checkpoint arena cursor")),
        };
        bytes.push(tag);
        bytes.extend(self.learning_rate.to_le_bytes());
        bytes.extend(cursor.to_le_bytes());
        Ok(())
    }

    fn decode(data: &mut &[u8]) -> io::Result<Self> {
        let tag = word::<1>(data)?[0];
        let learning_rate = f32::from_le_bytes(word(data)?);
        if !crate::lif::valid_learning_rate(learning_rate) {
            return Err(invalid("invalid checkpoint learning rate"));
        }
        let cursor = u64::from_le_bytes(word(data)?);
        let (arena, next_probe) = match tag {
            0 if cursor == 0 => (TrainingArena::Calibration, None),
            1 => (TrainingArena::Hall, Some(cursor)),
            2 => (TrainingArena::MovingHall, Some(cursor)),
            _ => return Err(invalid("invalid checkpoint arena cursor")),
        };
        Ok(Self { arena, learning_rate, next_probe })
    }
}

pub struct Checkpoint {
    pub id: Id,
    pub progress: Progress,
    pub parent: Option<Id>,
    pub weights: Vec<f32>,
    pub encoding: Encoding,
    pub recipe: Option<String>,
    pub resume: Option<ResumeState>,
    delta_depth: u8,
}

pub struct Store {
    root: PathBuf,
    weight_count: usize,
}

pub struct ModelLock {
    #[cfg(unix)]
    _file: File,
    #[cfg(not(unix))]
    path: PathBuf,
}

#[cfg(not(unix))]
impl Drop for ModelLock {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

impl Store {
    pub fn new(root: PathBuf, weight_count: usize) -> Self {
        Self { root, weight_count }
    }

    pub fn lock_model(&self, name: &str) -> io::Result<ModelLock> {
        validate_name(name)?;
        let directory = self.root.join(name);
        fs::create_dir_all(&directory)?;
        let path = directory.join(".training.lock");
        let busy = || io::Error::new(io::ErrorKind::WouldBlock, format!("model {name} is already locked for learning"));
        #[cfg(unix)]
        {
            use std::os::fd::AsRawFd;
            let file = OpenOptions::new().write(true).create(true).truncate(false).open(path)?;
            // The open file description holds the lock until it closes.
            if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
                let error = io::Error::last_os_error();
                return Err(if error.kind() == io::ErrorKind::WouldBlock { busy() } else { error });
            }
            Ok(ModelLock { _file: file })
        }
        #[cfg(not(unix))]
        {
            OpenOptions::new().write(true).create_new(true).open(&path).map_err(|error| {
                if error.kind() == io::ErrorKind::AlreadyExists { busy() } else { error }
            })?;
            Ok(ModelLock { path })
        }
    }

    pub fn revisions(&self, name: &str) -> io::Result<Vec<Id>> {
        validate_name(name)?;
        let entries = match fs::read_dir(self.root.join(name)) {
            Ok(entries) => entries,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(error) => return Err(error),
        };
        let mut revisions = Vec::new();
        for entry in entries {
            let entry = entry?;
            if !entry.file_type()?.is_file() {
                continue;
            }
            let file_name = entry.file_name();
            let Some(number) = file_name.to_str().and_then(|s| s.strip_suffix(".mck")) else {
                continue;
            };
            if number.len() == 20 && number.bytes().all(|byte| byte.is_ascii_digit()) {
                if let Ok(revision) = number.parse::<u64>() {
                    if revision != 0 {
                        revisions.push(Id { name: name.to_owned(), revision });
                    }
                }
            }
        }
        revisions.sort_unstable_by_key(|id| id.revision);
        Ok(revisions)
    }

    pub fn latest(&self, name: &str) -> io::Result<Option<Id>> {
        Ok(self.revisions(name)?.pop())
    }

    pub fn generated_baseline(&self, weights: Vec<f32>, recipe: &str) -> io::Result<Checkpoint> {
        if weights.len() != self.weight_count || weights.iter().any(|weight| !weight.is_finite()) {
            return Err(invalid("invalid baseline weights"));
        }
        Ok(Checkpoint {
            id: Id { name: BASELINE.to_owned(), revision: 1 },
            progress: Progress::default(), parent: None, weights, encoding: Encoding::Full,
            recipe: Some(recipe.to_owned()), resume: None, delta_depth: 0,
        })
    }

    pub fn model_heads(&self) -> io::Result<Vec<Id>> {
        let entries = match fs::read_dir(&self.root) {
            Ok(entries) => entries,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(error) => return Err(error),
        };
        let mut heads = Vec::new();
        for entry in entries {
            let entry = entry?;
            if !entry.file_type()?.is_dir() {
                continue;
            }
            let name = entry.file_name();
            let Some(name) = name.to_str() else { continue };
            if validate_name(name).is_ok() {
                match self.latest(name) {
                    Ok(head) => heads.extend(head),
                    Err(error) => eprintln!("Model {name} is unavailable: {error}"),
                }
            }
        }
        Ok(heads)
    }

    pub fn load(&self, id: &Id) -> io::Result<Checkpoint> {
        self.read(id, MAX_DELTA_DEPTH)
    }

    fn read(&self, id: &Id, remaining: u8) -> io::Result<Checkpoint> {
        validate_name(&id.name)?;
        let path = self.root.join(&id.name).join(file_name(id.revision));
        let limit = (4 * self.weight_count + 128 + MAX_RECIPE_BYTES) as u64;
        let mut bytes = Vec::new();
        File::open(&path).map_err(|error| {
            io::Error::new(error.kind(), format!("open checkpoint {id}: {error}"))
        })?.take(limit + 1).read_to_end(&mut bytes)?;
        if bytes.len() as u64 > limit {
            return Err(invalid("checkpoint exceeds the size limit for this model"));
        }
        let mut data = bytes.as_slice();
        let version = word::<8>(&mut data)?;
        if &version != MAGIC_V1 && &version != MAGIC_V2 && &version != MAGIC_V3 {
            return Err(invalid("unsupported checkpoint version"));
        }
        if &version == MAGIC_V3 {
            let end = bytes.len().checked_sub(8).filter(|end| *end >= 8)
                .ok_or_else(|| invalid("truncated checkpoint checksum"))?;
            let expected = u64::from_le_bytes(bytes[end..].try_into().expect("eight-byte checksum"));
            if expected != fingerprint(bytes[..end].iter().copied()) {
                return Err(invalid("checkpoint checksum does not match"));
            }
            data = &bytes[8..end];
        }
        let encoding = word::<1>(&mut data)?[0];
        let progress = Progress {
            episodes: u64::from_le_bytes(word(&mut data)?),
            updates: u64::from_le_bytes(word(&mut data)?),
        };
        let revision = u64::from_le_bytes(word(&mut data)?);
        let name_len = usize::from(word::<1>(&mut data)?[0]);
        let (name, mut payload) = data.split_at_checked(name_len).ok_or_else(|| invalid("truncated checkpoint parent"))?;
        let name = std::str::from_utf8(name).map_err(|_| invalid("invalid checkpoint parent name"))?;
        if revision != 0 {
            validate_name(name)?;
        } else if !name.is_empty() {
            return Err(invalid("invalid checkpoint parent revision"));
        }
        let (recipe, fingerprint) = if &version != MAGIC_V1 {
            let fingerprint = u64::from_le_bytes(word(&mut payload)?);
            let length = usize::from(u16::from_le_bytes(word(&mut payload)?));
            if length > MAX_RECIPE_BYTES {
                return Err(invalid("checkpoint recipe exceeds its size limit"));
            }
            let (recipe, remaining_payload) = payload.split_at_checked(length)
                .ok_or_else(|| invalid("truncated checkpoint recipe"))?;
            payload = remaining_payload;
            let recipe = std::str::from_utf8(recipe).map_err(|_| invalid("invalid checkpoint recipe"))?;
            (Some(recipe.to_owned()), Some(fingerprint))
        } else {
            (None, None)
        };
        let resume = if &version == MAGIC_V3 { Some(ResumeState::decode(&mut payload)?) } else { None };
        let (weights, encoding, delta_depth) = match encoding {
            b'F' if payload.len() == 4 * self.weight_count => {
                let weights = payload.chunks_exact(4).map(|bytes| {
                    f32::from_le_bytes(bytes.try_into().expect("four-byte weight"))
                }).collect();
                (weights, Encoding::Full, 0)
            }
            b'D' if remaining > 0 && revision > 0 && payload.len().is_multiple_of(8) => {
                let parent = self.read(&Id { name: name.to_owned(), revision }, remaining - 1)?;
                let mut weights = parent.weights;
                let mut previous = None;
                for entry in payload.chunks_exact(8) {
                    let index = u32::from_le_bytes(entry[..4].try_into().expect("four-byte index")) as usize;
                    if index >= weights.len() || previous.is_some_and(|prior| index <= prior) {
                        return Err(invalid("invalid or unordered delta index"));
                    }
                    weights[index] = f32::from_le_bytes(entry[4..].try_into().expect("four-byte weight"));
                    previous = Some(index);
                }
                (weights, Encoding::Delta, parent.delta_depth + 1)
            }
            _ => return Err(invalid("invalid checkpoint payload or delta chain")),
        };
        if weights.iter().any(|weight| !weight.is_finite()) {
            return Err(invalid("nonfinite checkpoint weight"));
        }
        if fingerprint.is_some_and(|expected| expected != weights_fingerprint(&weights)) {
            return Err(invalid("checkpoint weight fingerprint does not match"));
        }
        let parent = (revision != 0).then(|| Id { name: name.to_owned(), revision });
        Ok(Checkpoint { id: id.clone(), progress, parent, weights, encoding, recipe, resume, delta_depth })
    }

    pub fn save(
        &self, id: Id, progress: Progress, weights: Vec<f32>,
        parent: Option<&Checkpoint>, preferred: Encoding, recipe: Option<&str>,
    ) -> io::Result<(Checkpoint, Encoding)> {
        self.save_inner(id, progress, weights, parent, preferred, recipe, None, None)
    }

    pub fn save_training(
        &self, id: Id, progress: Progress, weights: Vec<f32>,
        parent: &Checkpoint, preferred: Encoding, recipe: &str, resume: ResumeState,
    ) -> io::Result<(Checkpoint, Encoding)> {
        self.save_inner(id, progress, weights, Some(parent), preferred, Some(recipe), Some(resume), None)
    }

    /// Write a self-contained snapshot to this store with the original revision and provenance.
    pub fn export_full(&self, checkpoint: Checkpoint) -> io::Result<Checkpoint> {
        let Checkpoint { id, progress, parent, weights, recipe, resume, .. } = checkpoint;
        self.save_inner(id, progress, weights, None, Encoding::Full, recipe.as_deref(), resume, parent.as_ref())
            .map(|(checkpoint, _)| checkpoint)
    }

    fn save_inner(
        &self, id: Id, progress: Progress, weights: Vec<f32>,
        parent: Option<&Checkpoint>, preferred: Encoding, recipe: Option<&str>, resume: Option<ResumeState>,
        lineage: Option<&Id>,
    ) -> io::Result<(Checkpoint, Encoding)> {
        validate_name(&id.name)?;
        if weights.len() != self.weight_count || weights.iter().any(|weight| !weight.is_finite()) {
            return Err(invalid("invalid checkpoint weights"));
        }
        let delta = parent.filter(|parent| {
            preferred == Encoding::Delta && parent.delta_depth < MAX_DELTA_DEPTH
        }).and_then(|parent| sparse_delta(&parent.weights, &weights));
        let (encoding, marker, delta_depth) = match (&delta, parent) {
            (Some(_), Some(parent)) => (Encoding::Delta, b'D', parent.delta_depth + 1),
            _ => (Encoding::Full, b'F', 0),
        };
        if recipe.is_some_and(|value| value.len() > MAX_RECIPE_BYTES) {
            return Err(invalid("checkpoint recipe exceeds its size limit"));
        }
        let mut bytes = Vec::with_capacity(weights.len() * 4 + 128 + recipe.map_or(0, str::len));
        bytes.extend_from_slice(match (resume, recipe) {
            (Some(_), _) => MAGIC_V3,
            (None, Some(_)) => MAGIC_V2,
            (None, None) => MAGIC_V1,
        });
        bytes.push(marker);
        bytes.extend_from_slice(&progress.episodes.to_le_bytes());
        bytes.extend_from_slice(&progress.updates.to_le_bytes());
        let parent_id = parent.map(|checkpoint| &checkpoint.id).or(lineage);
        let (revision, name) = parent_id.map_or((0, ""), |parent| (parent.revision, parent.name.as_str()));
        bytes.extend_from_slice(&revision.to_le_bytes());
        bytes.push(name.len() as u8);
        bytes.extend_from_slice(name.as_bytes());
        if let Some(recipe) = recipe {
            bytes.extend_from_slice(&weights_fingerprint(&weights).to_le_bytes());
            bytes.extend_from_slice(&(recipe.len() as u16).to_le_bytes());
            bytes.extend_from_slice(recipe.as_bytes());
        }
        if let Some(resume) = resume {
            resume.encode(&mut bytes)?;
        }
        match delta {
            Some(delta) => bytes.extend(delta),
            None => bytes.extend(weights.iter().flat_map(|weight| weight.to_le_bytes())),
        }
        if resume.is_some() {
            let checksum = fingerprint(bytes.iter().copied());
            bytes.extend_from_slice(&checksum.to_le_bytes());
        }
        let sync_error = publish(&self.root.join(&id.name), &file_name(id.revision), &bytes).map_err(|error| {
            io::Error::new(error.kind(), format!("publish checkpoint {id}: {error}"))
        })?;
        if let Some(error) = sync_error {
            eprintln!("Checkpoint {id} was published, but its directory could not be synced: {error}");
        }
        Ok((Checkpoint { id, progress, parent: parent_id.cloned(), weights, encoding, recipe: recipe.map(str::to_owned), resume, delta_depth }, encoding))
    }
}

pub fn weights_fingerprint(weights: &[f32]) -> u64 {
    // FNV-1a over the little-endian IEEE 754 bytes.
    fingerprint(weights.iter().flat_map(|value| value.to_le_bytes()))
}

fn fingerprint(bytes: impl Iterator<Item = u8>) -> u64 {
    bytes.fold(0xcbf29ce484222325, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3)
    })
}

pub fn validate_name(name: &str) -> io::Result<()> {
    if name.is_empty() || name.len() > MAX_NAME
        || !name.bytes().all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || b"_-".contains(&byte))
    {
        return Err(invalid("model names must have 1–48 lowercase letters, digits, hyphens or underscores"));
    }
    Ok(())
}

fn file_name(revision: u64) -> String {
    format!("{revision:020}.mck")
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn word<const N: usize>(data: &mut &[u8]) -> io::Result<[u8; N]> {
    let (word, rest) = data.split_first_chunk::<N>().ok_or_else(|| invalid("truncated checkpoint"))?;
    *data = rest;
    Ok(*word)
}

fn sparse_delta(previous: &[f32], current: &[f32]) -> Option<Vec<u8>> {
    let full_len = current.len() * 4;
    let mut delta = Vec::new();
    for (index, (&old, &new)) in previous.iter().zip(current).enumerate() {
        if old.to_bits() != new.to_bits() {
            if delta.len() + 8 >= full_len {
                return None;
            }
            delta.extend_from_slice(&(index as u32).to_le_bytes());
            delta.extend_from_slice(&new.to_le_bytes());
        }
    }
    Some(delta)
}

// Return post-publication sync failures separately from a failed publication.
fn publish(directory: &Path, name: &str, bytes: &[u8]) -> io::Result<Option<io::Error>> {
    fs::create_dir_all(directory)?;
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_nanos();
    let sequence = TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed);
    let temporary = directory.join(format!(".pending-{}-{stamp}-{sequence}", std::process::id()));
    let mut file = OpenOptions::new().write(true).create_new(true).open(&temporary)?;
    let result = (|| {
        file.write_all(bytes)?;
        file.sync_all()?;
        drop(file);
        // Publication exposes the complete file and fails if the revision already exists.
        fs::hard_link(&temporary, directory.join(name))
    })();
    let _ = fs::remove_file(&temporary);
    result?;
    #[cfg(unix)]
    for ancestor in directory.ancestors().take(3) {
        let path = if ancestor.as_os_str().is_empty() { Path::new(".") } else { ancestor };
        if let Err(error) = File::open(path).and_then(|file| file.sync_all()) {
            return Ok(Some(io::Error::new(error.kind(), format!("{}: {error}", path.display()))));
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TestDirectory(PathBuf);

    impl TestDirectory {
        fn new() -> Self {
            let path = std::env::temp_dir().join(format!("mantis-checkpoints-{}-{}", std::process::id(),
                TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed)));
            fs::create_dir(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for TestDirectory {
        fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); }
    }

    fn id(name: &str, revision: u64) -> Id {
        Id { name: name.to_owned(), revision }
    }

    #[test]
    fn sparse_revisions_reopen_bit_exactly_and_keep_their_shared_parent() {
        let dir = TestDirectory::new();
        let store = Store::new(dir.0.clone(), 8);
        let baseline = id(BASELINE, 1);
        let branch = id("branch", 1);
        let resumed = id("branch", 2);
        let (parent, _) = store.save(baseline.clone(), Progress::default(), vec![0.0; 8], None, Encoding::Full, None).unwrap();
        let mut weights = parent.weights.clone();
        weights[5] = -0.0;
        let progress = Progress { episodes: 1, updates: 8 };
        let (_, encoding) = store.save(branch.clone(), progress, weights, Some(&parent), Encoding::Delta, None).unwrap();
        assert_eq!(encoding, Encoding::Delta);
        assert_eq!(store.latest("branch").unwrap(), Some(branch.clone()));

        let store = Store::new(dir.0.clone(), 8);
        let saved = store.load(&branch).unwrap();
        assert_eq!(saved.progress, progress);
        assert_eq!(saved.weights[5].to_bits(), (-0.0_f32).to_bits());
        let mut weights = saved.weights.clone();
        weights[3] = 1.25;
        let progress = Progress { episodes: 2, updates: 17 };
        store.save(resumed.clone(), progress, weights, Some(&saved), Encoding::Delta, None).unwrap();
        assert_eq!(store.latest("branch").unwrap(), Some(resumed.clone()));
        let final_weights = store.load(&resumed).unwrap().weights;
        assert_eq!(final_weights[3], 1.25);
        assert_eq!(final_weights[5].to_bits(), (-0.0_f32).to_bits());
        assert_eq!(store.load(&baseline).unwrap().weights[5].to_bits(), 0.0_f32.to_bits());
        assert_eq!(store.load(&branch).unwrap().weights[3], 0.0);
    }

    #[test]
    fn dense_and_long_deltas_become_portable_full_snapshots() {
        let dir = TestDirectory::new();
        let store = Store::new(dir.0.clone(), 8);
        let (baseline, _) = store.save(id(BASELINE, 1), Progress::default(), vec![0.0; 8], None, Encoding::Full, None).unwrap();
        let (dense, encoding) = store.save(id("dense", 1), Progress::default(), vec![1.0; 8], Some(&baseline), Encoding::Delta, None).unwrap();
        assert_eq!(encoding, Encoding::Full);
        let mut parent = baseline;
        for index in 1..=u64::from(MAX_DELTA_DEPTH) + 1 {
            let (saved, encoding) = store.save(id("chain", index), Progress::default(), vec![0.0; 8], Some(&parent), Encoding::Delta, None).unwrap();
            assert_eq!(encoding, if index <= u64::from(MAX_DELTA_DEPTH) { Encoding::Delta } else { Encoding::Full });
            assert_eq!(store.load(&saved.id).unwrap().weights, saved.weights);
            parent = saved;
        }
        fs::remove_dir_all(dir.0.join(BASELINE)).unwrap();
        assert_eq!(store.load(&dense.id).unwrap().weights, dense.weights);
        assert_eq!(store.load(&parent.id).unwrap().weights, parent.weights);
        assert!(store.load(&id("chain", 1)).is_err());
    }

    #[test]
    fn catalog_finds_latest_checkpoint_files_and_ignores_unrelated_entries() {
        let dir = TestDirectory::new();
        let store = Store::new(dir.0.clone(), 8);
        let progress = Progress::default();
        assert!(Store::new(dir.0.join("missing"), 8).model_heads().unwrap().is_empty());
        store.save(id("alpha", 1), progress, vec![1.0; 8], None, Encoding::Full, None).unwrap();
        store.save(id("alpha", 2), progress, vec![2.0; 8], None, Encoding::Full, None).unwrap();
        store.save(id("zeta", 1), progress, vec![3.0; 8], None, Encoding::Full, None).unwrap();
        fs::create_dir(dir.0.join("alpha").join(file_name(3))).unwrap();
        fs::create_dir(dir.0.join("random-folder")).unwrap();
        fs::write(dir.0.join("README.txt"), "unrelated").unwrap();
        fs::write(dir.0.join("alpha").join(".pending-42"), "incomplete").unwrap();
        fs::write(dir.0.join("alpha").join("99999999999999999999.mck"), "out of range").unwrap();
        let mut heads = store.model_heads().unwrap();
        heads.sort_by(|left, right| left.name.cmp(&right.name));
        assert_eq!(heads, vec![id("alpha", 2), id("zeta", 1)]);
    }

    #[test]
    fn a_second_writer_cannot_start_for_the_same_model() {
        let dir = TestDirectory::new();
        let store = Store::new(dir.0.clone(), 8);
        let writer = store.lock_model("visor").unwrap();
        assert!(matches!(store.lock_model("visor"), Err(error) if error.kind() == io::ErrorKind::WouldBlock));
        assert!(store.lock_model("another-model").is_ok());
        drop(writer);
        assert!(store.lock_model("visor").is_ok());
    }

    #[test]
    fn corrupted_payload_cannot_be_loaded_as_weights() {
        let dir = TestDirectory::new();
        let store = Store::new(dir.0.clone(), 8);
        let checkpoint = id("visor", 1);
        store.save(checkpoint.clone(), Progress::default(), vec![1.0; 8], None, Encoding::Full, None).unwrap();
        let path = dir.0.join("visor").join(file_name(1));
        let bytes = fs::read(&path).unwrap();
        fs::write(&path, &bytes[..bytes.len() - 1]).unwrap();
        assert!(matches!(store.load(&checkpoint), Err(error) if error.kind() == io::ErrorKind::InvalidData));
        let mut bytes = bytes;
        let last_weight = bytes.len() - 4;
        bytes[last_weight..].copy_from_slice(&f32::NAN.to_le_bytes());
        fs::write(&path, bytes).unwrap();
        assert!(matches!(store.load(&checkpoint), Err(error) if error.kind() == io::ErrorKind::InvalidData));
    }

    #[test]
    fn version_two_deltas_can_reopen_version_one_parents() {
        let dir = TestDirectory::new();
        let store = Store::new(dir.0.clone(), 8);
        let (parent, _) = store.save(id("visor", 1), Progress::default(), vec![1.0; 8], None, Encoding::Full, None).unwrap();
        let mut weights = parent.weights.clone();
        weights[1] = 2.0;
        let recipe = "arena=hall-moving\nlearning_rate=0.016\n";
        let revision = id("visor", 2);
        store.save(revision.clone(), Progress::default(), weights.clone(), Some(&parent), Encoding::Delta, Some(recipe)).unwrap();
        let reopened = store.load(&revision).unwrap();
        assert_eq!(reopened.recipe.as_deref(), Some(recipe));
        assert_eq!(reopened.weights, weights);
        assert_eq!(reopened.encoding, Encoding::Delta);
        assert!(store.load(&parent.id).unwrap().recipe.is_none());
        let path = dir.0.join("visor").join(file_name(2));
        let mut bytes = fs::read(&path).unwrap();
        let last_weight = bytes.len() - 4;
        bytes[last_weight..].copy_from_slice(&3.0_f32.to_le_bytes());
        fs::write(path, bytes).unwrap();
        assert!(matches!(store.load(&revision), Err(error) if error.to_string().contains("fingerprint")));
    }

    #[test]
    fn version_three_saves_resume_settings_and_checks_header_integrity() {
        let dir = TestDirectory::new();
        let store = Store::new(dir.0.clone(), 8);
        let baseline = store.generated_baseline(vec![1.0; 8], "baseline").unwrap();
        store.save(baseline.id.clone(), baseline.progress, baseline.weights.clone(), None, Encoding::Full, None).unwrap();
        let revision = id("visor", 1);
        let resume = ResumeState { arena: TrainingArena::Hall, learning_rate: 0.008, next_probe: Some(110) };
        store.save_training(revision.clone(), Progress { episodes: 10, updates: 10 },
            vec![1.0; 8], &baseline, Encoding::Delta, "hall", resume).unwrap();
        let loaded = store.load(&revision).unwrap();
        assert_eq!(loaded.resume, Some(resume));
        assert_eq!(loaded.encoding, Encoding::Delta);
        let path = dir.0.join("visor").join(file_name(1));
        let mut bytes = fs::read(&path).unwrap();
        bytes[9] ^= 1;
        fs::write(path, bytes).unwrap();
        assert!(matches!(store.load(&revision), Err(error) if error.to_string().contains("checksum")));
    }

    #[test]
    fn exporting_a_delta_preserves_lineage_without_needing_the_parent() {
        let source = TestDirectory::new();
        let destination = TestDirectory::new();
        let store = Store::new(source.0.clone(), 8);
        let target = Store::new(destination.0.clone(), 8);
        let baseline = store.generated_baseline(vec![1.0; 8], "baseline").unwrap();
        let (baseline, _) = store.save(baseline.id, baseline.progress, baseline.weights,
            None, Encoding::Full, Some("baseline")).unwrap();
        let revision = id("visor", 1);
        let resume = ResumeState { arena: TrainingArena::Hall, learning_rate: 0.008, next_probe: Some(110) };
        let (_, encoding) = store.save_training(revision.clone(), Progress::default(),
            vec![1.0; 8], &baseline, Encoding::Delta, "hall", resume).unwrap();
        assert_eq!(encoding, Encoding::Delta);
        target.export_full(store.load(&revision).unwrap()).unwrap();
        let copy = target.load(&revision).unwrap();
        assert_eq!(copy.encoding, Encoding::Full);
        assert_eq!(copy.parent, Some(baseline.id));
        assert_eq!(copy.resume, Some(resume));
        assert_eq!(copy.weights, vec![1.0; 8]);
        assert!(target.latest(BASELINE).unwrap().is_none());
    }

    #[test]
    fn an_existing_revision_cannot_be_overwritten() {
        let dir = TestDirectory::new();
        let store = Store::new(dir.0.clone(), 8);
        let file = id("run", 1);
        store.save(file.clone(), Progress::default(), vec![1.0; 8], None, Encoding::Full, None).unwrap();
        let result = store.save(file.clone(), Progress::default(), vec![2.0; 8], None, Encoding::Full, None);
        assert!(matches!(result, Err(error) if error.kind() == io::ErrorKind::AlreadyExists));
        assert_eq!(store.load(&file).unwrap().weights, vec![1.0; 8]);
        assert_eq!(fs::read_dir(dir.0.join("run")).unwrap().count(), 1);
    }
}
