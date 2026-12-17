//! Adapt Parquet's async interface to the same object_store version as Lance.
use bytes::Bytes;
use futures::future::BoxFuture;
use object_store::{GetOptions, GetRange, ObjectStore, ObjectStoreExt, path::Path};
use parquet::{
    arrow::{
        arrow_reader::ArrowReaderOptions,
        async_reader::{AsyncFileReader, MetadataSuffixFetch},
        async_writer::AsyncFileWriter,
    },
    errors::{ParquetError, Result},
    file::metadata::{ParquetMetaData, ParquetMetaDataReader},
};
use std::{ops::Range, sync::Arc};
use tokio::io::AsyncWriteExt;

pub struct Input {
    pub store: Arc<dyn ObjectStore>,
    pub path: Path,
}
impl MetadataSuffixFetch for &mut Input {
    fn fetch_suffix(&mut self, suffix: usize) -> BoxFuture<'_, Result<Bytes>> {
        Box::pin(async move {
            let options = GetOptions {
                range: Some(GetRange::Suffix(suffix as u64)),
                ..Default::default()
            };
            self.store
                .get_opts(&self.path, options)
                .await
                .map_err(|e| ParquetError::External(Box::new(e)))?
                .bytes()
                .await
                .map_err(|e| ParquetError::External(Box::new(e)))
        })
    }
}
impl AsyncFileReader for Input {
    fn get_bytes(&mut self, range: Range<u64>) -> BoxFuture<'_, Result<Bytes>> {
        Box::pin(async move {
            self.store
                .get_range(&self.path, range)
                .await
                .map_err(|e| ParquetError::External(Box::new(e)))
        })
    }
    fn get_byte_ranges(&mut self, ranges: Vec<Range<u64>>) -> BoxFuture<'_, Result<Vec<Bytes>>> {
        Box::pin(async move {
            self.store
                .get_ranges(&self.path, &ranges)
                .await
                .map_err(|e| ParquetError::External(Box::new(e)))
        })
    }
    fn get_metadata<'a>(
        &'a mut self,
        options: Option<&'a ArrowReaderOptions>,
    ) -> BoxFuture<'a, Result<Arc<ParquetMetaData>>> {
        Box::pin(async move {
            let mut reader = ParquetMetaDataReader::new()
                .with_metadata_options(options.map(|o| o.metadata_options().clone()));
            if let Some(o) = options {
                reader = reader
                    .with_column_index_policy(o.column_index_policy())
                    .with_offset_index_policy(o.offset_index_policy());
            }
            Ok(Arc::new(reader.load_via_suffix_and_finish(self).await?))
        })
    }
}
pub struct Output(pub Box<dyn lance_io::traits::Writer>);
impl AsyncFileWriter for Output {
    fn write(&mut self, bytes: Bytes) -> BoxFuture<'_, Result<()>> {
        Box::pin(async move {
            self.0.write_all(&bytes).await?;
            Ok(())
        })
    }
    fn complete(&mut self) -> BoxFuture<'_, Result<()>> {
        Box::pin(async move {
            lance_io::traits::Writer::shutdown(&mut self.0)
                .await
                .map_err(|e| ParquetError::External(Box::new(e)))?;
            Ok(())
        })
    }
}
