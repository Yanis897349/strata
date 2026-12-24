use std::{
    collections::BTreeSet,
    env, fs,
    io::{self, ErrorKind, Read, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

use tempfile::NamedTempFile;

use crate::Result;

const DICOM_PREFIX: &str = "DICM";

pub(super) fn check() -> Result<BTreeSet<PathBuf>> {
    let root = git(&["rev-parse", "--show-toplevel"])?;
    env::set_current_dir(root.trim_end_matches(['\r', '\n']))?;
    check_index()?;

    let root = fs::canonicalize(".")?;
    let mut files = BTreeSet::new();
    let names = git(&[
        "ls-files",
        "-z",
        "--cached",
        "--others",
        "--exclude-standard",
    ])?;
    for name in names.split_terminator('\0') {
        let path = Path::new(name);
        // A tracked directory may have been replaced with a symlink.
        if path.is_file() && path.canonicalize()? == root.join(path) {
            check_header(fs::File::open(path)?)?;
            files.insert(path.to_owned());
        }
    }
    Ok(files)
}

fn git(args: &[&str]) -> Result<String> {
    let output = Command::new("git").args(args).output()?;
    match (output.status.code(), args) {
        (Some(0), _) => {}
        // git grep returns 1 for a successful search with no matches.
        (Some(1), ["grep", ..]) if output.stderr.is_empty() => {}
        // Git diagnostics can include private filenames.
        _ => return Err("Could not inspect Git files. Check the repository privately.".into()),
    }
    // FromUtf8Error's Debug output includes the original bytes.
    String::from_utf8(output.stdout).map_err(|_| "Git returned non-UTF-8 data.".into())
}

fn check_index() -> Result<()> {
    let ignore = Path::new(".gitignore");
    if !ignore.symlink_metadata()?.is_file() {
        return Err("Expected a regular .gitignore file".into());
    }
    check_exclusions(ignore)?;
    if !git(&["ls-files", "--cached", "--", ".gitignore"])?.is_empty() {
        let staged = git(&["cat-file", "blob", ":.gitignore"])?;
        if staged != fs::read_to_string(ignore)? {
            // A partially staged change can remove rules from the working copy.
            let mut rules = NamedTempFile::new()?;
            rules.write_all(staged.as_bytes())?;
            check_exclusions(rules.path())?;
        }
    }

    // Search the actual index. A clean diff does not guarantee the working
    // bytes match the staged blob (filters, assume-unchanged, sparse checkouts).
    let candidates = git(&["grep", "--cached", "--text", "-lzF", DICOM_PREFIX, "--"])?;
    for path in candidates.split_terminator('\0') {
        let mut child = Command::new("git")
            .args(["cat-file", "blob", &format!(":./{path}")])
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()?;
        let mut blob = child.stdout.take().ok_or("Missing Git output pipe")?;
        let header = check_header(&mut blob);
        // Drain without buffering a potentially large blob in memory.
        let drained = io::copy(&mut blob, &mut io::sink());
        let status = child.wait()?;
        header?;
        drained?;
        if !status.success() {
            return Err("Could not inspect a staged file. Check the index privately.".into());
        }
    }
    Ok(())
}

fn check_exclusions(rules: &Path) -> Result<()> {
    // Use only the project rules, even when a contributor has global excludes.
    let ignored = git(&[
        "-c",
        "core.ignoreCase=true",
        "ls-files",
        "-z",
        "--cached",
        "--ignored",
        "--exclude-from",
        rules.to_str().ok_or("Non-UTF-8 rules path")?,
    ])?;
    let count = ignored.split_terminator('\0').count();
    if count != 0 {
        return Err(format!(
            "{count} tracked file(s) match .gitignore. Inspect the index privately before sharing."
        )
        .into());
    }
    Ok(())
}

fn check_header(mut reader: impl Read) -> Result<()> {
    // DICOM PS3.10 files can have no extension. Inspect the preamble and prefix.
    const PREAMBLE: usize = 128;
    let mut header = [0; PREAMBLE + DICOM_PREFIX.len()];
    match reader.read_exact(&mut header) {
        Ok(()) if &header[PREAMBLE..] == DICOM_PREFIX.as_bytes() => {
            Err("DICOM header found. Inspect files privately before sharing.".into())
        }
        Err(error) if error.kind() != ErrorKind::UnexpectedEof => Err(error.into()),
        _ => Ok(()),
    }
}
