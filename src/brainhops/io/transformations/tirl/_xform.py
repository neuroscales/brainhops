"""The chain of transformations stored in a TIRL file."""

__all__ = ["TIRLTransform"]

# dependencies
import typing_extensions as tx
from bagof.magic import Inherit, NoRepr

# internals
from brainhops._core import path
from brainhops._core.properties import smartproperty
from brainhops.datamodel import transformations as _xforms
from brainhops.io.base._base import register_format
from brainhops.io.base.parsers import BinaryFileReader
from brainhops.io.transformations.base import TransformationFormat

# this format
from ._metadata import TIRLMetadata
from ._nodes import record_to_transformations
from ._raw import TIRLRaw


@register_format
class TIRLTransform(
    BinaryFileReader,
    TransformationFormat,
    _xforms.ImmutableSequence,
):
    """The transformations stored in a TIRL (`.timg`) file.

    The transformation is an
    [`ImmutableSequence`][brainhops.datamodel.transformations.ImmutableSequence]
    of the transformations of the file, in the order they are applied.
    For an image, the sequence starts with the grid of its voxels and
    continues with the chain that places them in the physical space of
    the image. The package documentation lists the objects of TIRL that
    are decoded (see [`brainhops.io.transformations.tirl`][]).

    The content of the file is held as a [`TIRLRaw`][] record by the
    [`TIRLMetadata`][] of the transformation. The chain is decoded from
    the record when it is first used, and it is then cached. TIRL files
    cannot be written, so the class has no writer, and a chain that is
    assigned stays in memory.
    """

    EXTENSIONS: tx.ClassVar[tx.Tuple[str, ...]] = (".timg",)
    HINTS: tx.ClassVar[tx.Tuple[str, ...]] = ("tirl", "timg")

    _metadata: NoRepr[tx.Optional[TIRLMetadata]] = Inherit(
        "metadata", default=None
    )

    metadata = smartproperty("metadata", invalidates="transformations")
    """The metadata of the file, which holds the file as a record.

    A transformation built from a chain has no metadata. Assigning other
    metadata drops the chain decoded from the old record.
    """

    @smartproperty(cache=True)
    def transformations(
        self,
    ) -> tx.Optional[tx.Tuple[_xforms.Transformation, ...]]:
        """The chain of transformations, in the order they are applied.

        Unless a chain was assigned, it is decoded from the record, and it
        is `None` without a record.
        """
        metadata = self.metadata
        if metadata is None or metadata.raw is None:
            return None
        return record_to_transformations(metadata.raw)

    # --- sniff --------------------------------------------------------

    @classmethod
    def sniff_fileobj(
        cls,
        file: tx.IO,
        error: tx.Union[bool, tx.Type[Exception]] = False,
        **kwargs,
    ) -> float:
        """Return the confidence that a stream holds a TIRL file.

        The stream is scored by [`TIRLRaw.sniff_fileobj`][].

        Parameters
        ----------
        file : IO
            The stream, open in binary mode.
        error : bool or type[Exception], default=False
            Whether to raise an error when the stream is not a TIRL file.
        **kwargs : Any
            Options of the reader, which are ignored.

        Returns
        -------
        float
            The confidence, between 0 and 1.
        """
        return TIRLRaw.sniff_fileobj(file, error=error)

    # --- from ---------------------------------------------------------

    @classmethod
    def from_filename(cls, filename: path.FilenameLike, **kwargs) -> tx.Self:
        """Read a file by its path, without reading its large arrays.

        Parameters
        ----------
        filename : path-like
            The path of the file.
        **kwargs : Any
            Refused, since the reader has no option.

        Returns
        -------
        Self
            The transformation.

        Raises
        ------
        ParserExistsError
            If the file does not exist.
        ParserContentError
            If the file is not a valid TIRL file.
        """
        return cls(metadata=TIRLMetadata.from_filename(filename, **kwargs))

    @classmethod
    def from_fileobj(cls, file: tx.BinaryIO, **kwargs) -> tx.Self:
        """Read a stream, with all its arrays.

        Parameters
        ----------
        file : BinaryIO
            The stream, open in binary mode.
        **kwargs : Any
            Refused, since the reader has no option.

        Returns
        -------
        Self
            The transformation.

        Raises
        ------
        ParserContentError
            If the stream does not hold a valid TIRL file.
        """
        return cls(metadata=TIRLMetadata.from_fileobj(file, **kwargs))
