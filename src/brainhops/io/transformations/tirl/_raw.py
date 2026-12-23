"""The record of a TIRL file: its JSON header and its binary blocks."""

__all__ = ["TIRLRaw"]

# stdlib
import json
import math

# dependencies
import numpy as np
import numpy.lib.format as npy
import typing_extensions as tx
from bagof.magic import Factory

# internals
from brainhops._core import path
from brainhops._core.streams import (
    open_compressed,
    open_decompressed,
    preserve_position,
)
from brainhops._core.strided import StridedProxy
from brainhops.io.base._internal_api import Raw, declined, no_options
from brainhops.io.base.parsers import (
    BinaryFileReader,
    Confidence,
    ParserContentError,
    ParserExistsError,
    ParserNotImplementedError,
)

MAGIC = b"TIRLFile"
"""The first bytes of a TIRL file."""

VERSION = (3, 7)
"""The latest version of the layout that is read."""

LOOKUP_TAG = b"LookupHeader"
"""The bytes that precede the table of the blocks."""

ARRAY_LABEL = b"NDArray"
"""The label of a block that holds a NumPy `.npy` stream."""

MEMMAP_LABEL = b"MemoryMap"
"""The label of a block that holds a JSON description and raw values."""

BYTES_LABEL = b"Bytes"
"""The label of a block that holds bytes."""

OPTION_OWNER = "TIRL reader"
"""What refuses unknown options, as the error message names it."""

_MAX_LABEL = 64
"""The longest label that is searched for its final null byte."""

_LAZY_BYTES = 2**16
"""The size in bytes above which an array is read only when it is used."""

BlockKey = tx.Union[str, tx.Tuple[tx.Any, ...]]
"""The key of a block: a string, or a tuple in older files."""


class TIRLRaw(Raw, BinaryFileReader):
    """Record of a TIRL file, which holds its JSON header and its blocks.

    The layout of the file is described in
    [`brainhops.io.transformations.tirl`][]. The header is kept as it is
    stored, so its references to the blocks are not resolved, and a file
    whose transformations cannot be decoded can still be read.

    When the file is read from its path, an array of more than 64 KiB is
    held as a [`StridedProxy`][brainhops._core.strided.StridedProxy],
    which opens the file again when the values are needed. A file read
    from a stream or from bytes cannot be opened again, so all its
    arrays are read at once. The record never keeps an open file, and it
    is never changed in place.
    """

    version: tx.Tuple[int, int] = VERSION
    """The major and minor version of the layout."""

    header: tx.Dict[str, tx.Any] = Factory(dict)
    """The JSON header, as stored."""

    blocks: tx.Dict[BlockKey, tx.Any] = Factory(dict)
    """The arrays and the bytes that the header refers to, by key."""

    # --- sniff --------------------------------------------------------

    @classmethod
    def sniff_fileobj(
        cls,
        file: tx.IO,
        error: tx.Union[bool, tx.Type[Exception]] = False,
        **kwargs,
    ) -> float:
        """Return the confidence that a stream holds a TIRL file.

        Only the first bytes are read, and the position of the stream is
        restored.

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
            `Confidence.CERTAIN` or `Confidence.NO`.
        """
        with preserve_position(file):
            if open_compressed(file).read(len(MAGIC)) == MAGIC:
                return Confidence.CERTAIN
        return declined(error, "Content is not a TIRL file")

    # --- from ---------------------------------------------------------

    @classmethod
    def from_filename(cls, filename: path.FilenameLike, **kwargs) -> "TIRLRaw":
        """Read the record of a file, without reading its large arrays.

        Parameters
        ----------
        filename : path-like
            The path of the file.
        **kwargs : Any
            Refused, since the reader has no option.

        Returns
        -------
        TIRLRaw
            The record.

        Raises
        ------
        TypeError
            If an option is given.
        ParserExistsError
            If the file does not exist.
        ParserContentError
            If the file is not a valid TIRL file.
        """
        no_options(kwargs, OPTION_OWNER)
        filename = path.Path(filename)
        if not filename.exists():
            raise ParserExistsError(f"No such file: {filename}")
        with open_decompressed(filename, "rb") as file:
            return _read_record(file, filename)

    @classmethod
    def from_fileobj(cls, file: tx.BinaryIO, **kwargs) -> "TIRLRaw":
        """Read the record of a stream, with all its arrays.

        The position of the stream is restored.

        Parameters
        ----------
        file : BinaryIO
            The stream, open in binary mode.
        **kwargs : Any
            Refused, since the reader has no option.

        Returns
        -------
        TIRLRaw
            The record.

        Raises
        ------
        TypeError
            If an option is given.
        ParserContentError
            If the stream does not hold a valid TIRL file.
        """
        no_options(kwargs, OPTION_OWNER)
        with preserve_position(file):
            return _read_record(open_compressed(file), None)


# ----------------------------------------------------------------------
#   READING
# ----------------------------------------------------------------------


def _read_record(file: tx.BinaryIO, source: tx.Optional[path.Path]) -> TIRLRaw:
    """Read a record from a decompressed stream.

    A large array is read later from the file at `source`, and at once
    when `source` is `None`.
    """
    start = file.tell()
    if file.read(len(MAGIC)) != MAGIC:
        raise ParserContentError(
            f"Not a TIRL file: it does not start with {MAGIC.decode()!r}."
        )
    major, minor = _read(file, 2)
    if (major, minor) > VERSION:
        raise ParserNotImplementedError(
            f"This TIRL file has version {major}.{minor}, and the latest "
            f"version that is read is {VERSION[0]}.{VERSION[1]}."
        )
    header = _read_json(file, "header")
    if not isinstance(header, dict):
        raise ParserContentError(
            f"The header of a TIRL file is a JSON object, not a "
            f"{type(header).__name__}."
        )
    if _read(file, len(LOOKUP_TAG)) != LOOKUP_TAG:
        raise ParserContentError("This TIRL file has no table of blocks.")
    keys = _read_json(file, "list of blocks")
    if not isinstance(keys, list):
        raise ParserContentError(
            "The keys of the blocks of a TIRL file are not a list."
        )
    offsets = [_read_size(file) for _ in keys]
    blocks = {}
    for key, offset in zip(keys, offsets):
        file.seek(start + offset)
        key = tuple(key) if isinstance(key, list) else key
        blocks[key] = _read_block(file, source)
    return TIRLRaw(version=(major, minor), header=header, blocks=blocks)


def _read(file: tx.BinaryIO, size: int) -> bytes:
    """Read exactly `size` bytes, or raise if the file is truncated."""
    content = file.read(size)
    if len(content) != size:
        raise ParserContentError(
            f"This TIRL file is truncated: {size} bytes were expected, and "
            f"{len(content)} were read."
        )
    return content


def _read_size(file: tx.BinaryIO) -> int:
    return int.from_bytes(_read(file, 8), "little")


def _read_json(file: tx.BinaryIO, what: str) -> tx.Any:
    """Read a size, then as many bytes of JSON."""
    content = _read(file, _read_size(file))
    try:
        return json.loads(content.decode("utf-8"))
    except ValueError as error:
        raise ParserContentError(
            f"The {what} of this TIRL file is not valid JSON."
        ) from error


def _read_block(file: tx.BinaryIO, source: tx.Optional[path.Path]) -> tx.Any:
    label = b""
    while not label.endswith(b"\0"):
        if len(label) > _MAX_LABEL:
            raise ParserContentError("A block of this TIRL file has no label.")
        label += _read(file, 1)
    label = label[:-1]
    if label == BYTES_LABEL:
        return _read(file, _read_size(file))
    if label == ARRAY_LABEL:
        shape, dtype, order = _read_npy_header(file)
    elif label == MEMMAP_LABEL:
        shape, dtype, order = _read_memmap_header(file)
    else:
        raise ParserContentError(
            f"Unknown type of block in a TIRL file: {label!r}."
        )
    return _read_array(file, source, shape, dtype, order)


_Layout = tx.Tuple[tx.Tuple[int, ...], np.dtype, str]


def _read_npy_header(file: tx.BinaryIO) -> _Layout:
    _read_size(file)
    try:
        version = npy.read_magic(file)
        if version == (1, 0):
            shape, fortran, dtype = npy.read_array_header_1_0(file)
        elif version == (2, 0):
            shape, fortran, dtype = npy.read_array_header_2_0(file)
        else:
            raise ValueError(f"unknown .npy version {version}")
    except ValueError as error:
        raise ParserContentError(
            f"An array of this TIRL file has an invalid header: {error}"
        ) from error
    return shape, dtype, "F" if fortran else "C"


def _read_memmap_header(file: tx.BinaryIO) -> _Layout:
    description = _read_json(file, "description of an array")
    try:
        shape, dtype, order = description
        shape, dtype = tuple(int(n) for n in shape), np.dtype(dtype)
    except (TypeError, ValueError) as error:
        raise ParserContentError(
            f"An array of this TIRL file has an invalid description: "
            f"{description}."
        ) from error
    # The order is a flag that is true for the C order. A string that
    # names the order is accepted too, since any string is true.
    if order not in ("C", "F"):
        order = "C" if order else "F"
    return shape, dtype, order


def _read_array(
    file: tx.BinaryIO,
    source: tx.Optional[path.Path],
    shape: tx.Tuple[int, ...],
    dtype: np.dtype,
    order: str,
) -> tx.Any:
    """Return the array whose values start at the position of the stream."""
    if dtype.hasobject:
        raise ParserNotImplementedError(
            "An array of this TIRL file holds pickled Python objects, "
            "which are not read because they could run any code."
        )
    count = math.prod(shape)
    size = count * dtype.itemsize
    if source is not None and size > _LAZY_BYTES:
        return StridedProxy.contiguous(
            source, dtype, shape, offset=file.tell(), order=order
        )
    # The array is a view of immutable bytes, so it is read-only.
    values = np.frombuffer(_read(file, size), dtype=dtype, count=count)
    return values.reshape(shape, order=order)
