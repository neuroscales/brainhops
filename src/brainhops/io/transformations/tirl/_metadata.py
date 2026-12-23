"""The metadata of a TIRL file."""

__all__ = ["TIRLMetadata"]

# dependencies
import typing_extensions as tx
from bagof.magic import NoRepr

# internals
from brainhops.io.base._base import register_format
from brainhops.io.metadata import MetadataFormat, MetadataReader

# this format
from ._raw import TIRLRaw


@register_format
class TIRLMetadata(MetadataReader, MetadataFormat):
    """Metadata of a TIRL file, which holds the file as a [`TIRLRaw`][].

    The file is read by the record, through
    [`MetadataReader`][brainhops.io.metadata.MetadataReader]. Reading the
    metadata of a file from its path does not read its large arrays, and
    the metadata keeps no open file. TIRL files cannot be written, so
    the metadata cannot be written either.
    """

    EXTENSIONS: tx.ClassVar[tx.Tuple[str, ...]] = (".timg",)
    HINTS: tx.ClassVar[tx.Tuple[str, ...]] = ("tirl", "timg")
    RAW: tx.ClassVar[type] = TIRLRaw

    raw: NoRepr[tx.Optional[TIRLRaw]] = None
    """The content of the file, or `None` for metadata without a record."""
