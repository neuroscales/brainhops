"""Reader of the files of TIRL, the Tensor Image Registration Library.

TIRL registers histology sections to MRI volumes, and saves its images,
with the chain of transformations that places them, in `.timg` files.
This package reads the transformations of such a file. The files cannot
be written.

The layout and the formulas follow the code of TIRL, by Istvan N. Huszar,
which is distributed under the Apache License 2.0.

## Layout

All integers are unsigned and little-endian.

| Content               | Stored as                                           |
| --------------------- | --------------------------------------------------- |
| `TIRLFile`            | 8 bytes                                             |
| major, minor version  | 2 integers of 1 byte                                |
| header                | its size (8 bytes), then JSON                       |
| `LookupHeader`        | 12 bytes                                            |
| keys of the blocks    | their size (8 bytes), then a JSON list              |
| offsets of the blocks | one integer of 8 bytes for each key                 |
| blocks                | a label, a null byte, a size (8 bytes), the content |

The JSON header is a tree of objects, each with a `type` and an `id`.
Arrays and bytes are stored in blocks, and a string such as
`<obj>key</obj>` stands for a block or for an object defined earlier in
the header. A block is labelled `NDArray` (a NumPy `.npy` stream),
`MemoryMap` (a JSON description, then the values) or `Bytes`.

## Transformations

The file is held as a [`TIRLRaw`][] record by [`TIRLMetadata`][], and a
[`TIRLTransform`][] decodes its chain from the record when the chain is
first used. Arrays larger than 64 KiB are read from the file only when
their values are needed.

| TIRL object                         | Transformation                        |
| ----------------------------------- | ------------------------------------- |
| `TxTranslation`                     | `Translation`                         |
| `TxScale`, `TxIsoScale`             | `Scaling`                             |
| `TxLinear`, `TxShear`, `TxRotation` | `Linear`                              |
| `TxRotation2D`, `TxAxisAngle`       | `Linear`, or `Affine` with a `centre` |
| `TxEulerAngles`, `TxQuaternion`     | `Linear`, or `Affine` with a `centre` |
| `TxAffine`                          | `Affine`                              |
| `TxIdentity`                        | `Identity`                            |
| `TxDirect`                          | `CoordinateField`                     |
| `TxDisplacementField`               | three transformations (see below)     |
| `Chain`                             | its transformations, in order         |
| `Domain`                            | its grid, then its two chains         |
| `TImage`                            | the `Domain` of its first layer       |

The grid of a domain is a `CartesianField`, or a `CoordinateField` when
the domain stores the coordinates of its points. The two chains of a
domain are applied in the order internal, then external.

TIRL stores displacements in the units of the space on which the field
acts, whereas a brainhops
[`DisplacementField`][brainhops.datamodel.transformations.DisplacementField]
works in the voxels of its own grid. A displacement field is therefore
read as an affine into the voxels of its domain, the displacements in
voxel units, and the affine back. The files do not name their spaces, so
the input and the output of these chains are not known.

## Not supported

The following objects raise a `ParserNotImplementedError` when they are
decoded, and the metadata of their file can still be read:

- `TxRbfDisplacementField`, whose vectors lie at scattered points and
  need the radial basis functions of TIRL to be interpolated;
- a displacement field whose domain is not a regular grid placed by an
  affine, or whose vectors leave the space of the grid;
- any other type of object, such as `TxEmbed`.
"""

__all__ = ["TIRLMetadata", "TIRLRaw", "TIRLTransform"]

from ._metadata import TIRLMetadata
from ._raw import TIRLRaw
from ._xform import TIRLTransform
