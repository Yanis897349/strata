//! Bounded local reads for user-selected images and installed graphs.
use std::{
    fs::{self, OpenOptions},
    io::{self, Read},
    path::Path,
    sync::atomic::{AtomicBool, Ordering},
};

pub(super) const BLOCK: usize = 64 * 1024;

#[derive(Clone, Copy)]
pub(super) enum Links {
    Follow,
    Reject,
}

pub(super) enum Error {
    Missing,
    Invalid,
    TooLarge,
    Read,
    Cancelled,
}

fn unavailable(error: io::Error) -> Error {
    if error.kind() == io::ErrorKind::NotFound {
        Error::Missing
    } else {
        Error::Read
    }
}

pub(super) fn read(
    path: &Path,
    links: Links,
    limit: u64,
    cancel: &AtomicBool,
) -> Result<Vec<u8>, Error> {
    let check = || {
        if cancel.load(Ordering::Relaxed) {
            Err(Error::Cancelled)
        } else {
            Ok(())
        }
    };
    check()?;
    let before = match links {
        Links::Follow => fs::metadata(path),
        Links::Reject => fs::symlink_metadata(path),
    }
    .map_err(unavailable)?;
    if !before.is_file() {
        return Err(Error::Invalid);
    }
    if before.len() > limit {
        return Err(Error::TooLarge);
    }
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        // A different file, including a FIFO, can appear after the stat.
        let flags = match links {
            Links::Follow => libc::O_NONBLOCK,
            Links::Reject => libc::O_NONBLOCK | libc::O_NOFOLLOW,
        };
        options.custom_flags(flags);
    }
    let mut file = options.open(path).map_err(unavailable)?;
    let opened = file.metadata().map_err(|_| Error::Read)?;
    if !opened.is_file() || opened.len() != before.len() {
        return Err(Error::Invalid);
    }
    let mut bytes = vec![0; usize::try_from(opened.len()).map_err(|_| Error::TooLarge)?];
    for chunk in bytes.chunks_mut(BLOCK) {
        check()?;
        file.read_exact(chunk).map_err(|_| Error::Read)?;
    }
    if file.read(&mut [0]).map_err(|_| Error::Read)? != 0 {
        return Err(Error::Invalid);
    }
    check()?;
    Ok(bytes)
}
