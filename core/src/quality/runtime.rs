//! Bounded loading and CPU execution for the two independently pinned graphs.
use std::{
    env,
    path::{Path, PathBuf},
    sync::{Arc, atomic::AtomicBool},
};

use rten::{DataType, Dimension, Model, NodeId, RunOptions, ThreadPool, ValueType, ValueView};
use sha2::{Digest, Sha256};

use super::{CONTRACT, Error, Export, Input, Result, check};
use crate::file;

impl Export {
    /// Hash the exact bounded buffer passed to RTen. There is no external
    /// weights or URL resolver.
    pub(super) fn read(&self, path: &Path, cancel: &AtomicBool) -> Result<Vec<u8>> {
        check(cancel)?;
        if !path.is_absolute() {
            return Err(Error::Incompatible);
        }
        #[cfg(windows)]
        if !matches!(
            path.components().next(),
            Some(std::path::Component::Prefix(p))
                if matches!(p.kind(), std::path::Prefix::Disk(_) | std::path::Prefix::VerbatimDisk(_))
        ) {
            return Err(Error::Incompatible);
        }
        let bytes = file::read(path, file::Links::Reject, self.max_model_bytes, cancel).map_err(
            |error| match error {
                file::Error::Missing => Error::Missing,
                file::Error::Invalid | file::Error::TooLarge => Error::Incompatible,
                file::Error::Read => Error::Failed,
                file::Error::Cancelled => Error::Cancelled,
            },
        )?;
        let digest: [u8; 32] = Sha256::digest(&bytes).into();
        if bytes.is_empty() || digest != self.sha256 {
            return Err(Error::Incompatible);
        }
        check(cancel)?;
        Ok(bytes)
    }
}

pub(super) struct Graph<const N: usize> {
    graph: Model,
    pool: Arc<ThreadPool>,
}

impl<const N: usize> Graph<N> {
    pub(super) fn installed(
        export: &Export,
        variable: &str,
        output: &str,
        cancel: &AtomicBool,
    ) -> Result<Self> {
        check(cancel)?;
        let path = match env::var_os(variable) {
            Some(path) => PathBuf::from(path),
            None => env::home_dir()
                .ok_or(Error::Missing)?
                .join(".strata/models")
                .join(&export.filename),
        };
        Self::from_path(export, &path, output, cancel)
    }

    pub(super) fn from_path(
        export: &Export,
        path: &Path,
        output: &str,
        cancel: &AtomicBool,
    ) -> Result<Self> {
        let graph = Model::load(export.read(path, cancel)?).map_err(|_| Error::Incompatible)?;
        check(cancel)?;
        let port = |ids: &[NodeId], name: &str, shape: &[usize]| {
            let [id] = ids else { return false };
            graph.node_info(*id).is_some_and(|node| {
                node.name() == Some(name)
                    && node.dtype() == Some(ValueType::Tensor(DataType::Float))
                    && node.shape().is_some_and(|dimensions| {
                        dimensions
                            .into_iter()
                            .eq(shape.iter().copied().map(Dimension::Fixed))
                    })
            })
        };
        if !port(graph.input_ids(), "image", &CONTRACT.shape())
            || !port(graph.output_ids(), output, &[1, N])
        {
            return Err(Error::Incompatible);
        }
        Ok(Self {
            graph,
            pool: Arc::new(ThreadPool::with_num_threads(1)),
        })
    }

    /// A graph call is indivisible. Discard a cancelled result even if the
    /// kernel completed successfully.
    ///
    /// # Errors
    /// Rejects incompatible shapes, failed execution and invalid measurements.
    /// Cancellation returns [`Error::Cancelled`] without any measurements.
    pub(super) fn predict(&self, input: &Input, cancel: &AtomicBool) -> Result<[f32; N]> {
        check(cancel)?;
        let input = ValueView::from_shape(CONTRACT.shape(), &input.0).map_err(|_| Error::Failed)?;
        let opts = RunOptions::default().with_thread_pool(Some(Arc::clone(&self.pool)));
        let output = self
            .graph
            .run_one(input.into(), Some(opts))
            .map_err(|_| Error::Failed)?;
        check(cancel)?;
        let (shape, values) = output
            .into_shape_vec::<f32, 2>()
            .map_err(|_| Error::Failed)?;
        if shape != [1, N] {
            return Err(Error::Incompatible);
        }
        values.try_into().map_err(|_| Error::Incompatible)
    }
}
