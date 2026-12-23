"""Transformations that the objects of a TIRL header decode into.

The rules are described in [`brainhops.io.transformations.tirl`][]. An
object of the header, once its references are resolved, is a dictionary
with a `type` and an `id`, which this module calls a node.
"""

__all__ = ["record_to_transformations"]

# stdlib
import ast
import math

# dependencies
import numpy as np
import typing_extensions as tx

# internals
from brainhops._core.backends import array_backend, to_backend, to_numpy
from brainhops._core.proxy import ArrayProxy
from brainhops._core.typing import ArrayProtocol
from brainhops.datamodel import systems as _systems
from brainhops.datamodel import transformations as _xforms
from brainhops.io.base.parsers import (
    ParserContentError,
    ParserNotImplementedError,
)

# this format
from ._raw import BlockKey, TIRLRaw

_Node = tx.Dict[str, tx.Any]
_Chain = tx.Tuple[_xforms.Transformation, ...]
_Decoder = tx.Callable[[_Node], _Chain]

_FIELDS = (_xforms.CoordinateField, _xforms.DisplacementField)
"""The transformations that no affine can stand for."""


def record_to_transformations(record: TIRLRaw) -> _Chain:
    """Decode the transformations of a TIRL file.

    Parameters
    ----------
    record : TIRLRaw
        The record of the file.

    Returns
    -------
    tuple of Transformation
        The transformations, in the order they are applied.

    Raises
    ------
    ParserNotImplementedError
        If an object is valid but cannot be represented.
    ParserContentError
        If the header is malformed.
    """
    return _decode(_resolve(record.header, dict(record.blocks)))


# ----------------------------------------------------------------------
#   REFERENCES
# ----------------------------------------------------------------------


def _untag(value: str, tag: str) -> tx.Optional[str]:
    """Return the text of `<tag>text</tag>`, or `None` for another string."""
    start, end = f"<{tag}>", f"</{tag}>"
    if value.startswith(start) and value.endswith(end):
        return value[len(start) : -len(end)]
    return None


def _resolve(value: tx.Any, objects: tx.Dict[BlockKey, tx.Any]) -> tx.Any:
    """Replace the tagged strings of a header by what they stand for.

    `objects` holds the blocks of the file by key, and each node is added
    to it once it is resolved, under its id followed by `_src`, because
    the nodes that follow may refer to it. TIRL visits the keys of an
    object in sorted order, so they are visited in the same order here.
    The first node of an id is the one that a reference stands for.

    A class is left as its name. It is never imported, because a file
    must not choose which modules are loaded.
    """
    if isinstance(value, str):
        return _resolve_string(value, objects)
    if isinstance(value, list):
        return [_resolve(item, objects) for item in value]
    if not isinstance(value, dict):
        return value
    node = {key: _resolve(value[key], objects) for key in sorted(value)}
    if node.get("type") and node.get("id"):
        key = node["id"]
        key = key + "_src" if isinstance(key, str) else (*key, "src")
        objects.setdefault(key, node)
    return node


def _resolve_string(value: str, objects: tx.Dict[BlockKey, tx.Any]) -> tx.Any:
    name = _untag(value, "class")
    if name is not None:
        return name
    number = _untag(value, "complex")
    if number is not None:
        return complex(number)
    key = _untag(value, "obj")
    if key is None:
        return value
    if key.startswith("("):
        # Before version 3.0, a key is the text of a tuple.
        try:
            key = ast.literal_eval(key)
        except (SyntaxError, ValueError) as error:
            raise ParserContentError(
                f"Malformed reference in a TIRL header: {value!r}."
            ) from error
    if key not in objects:
        raise ParserContentError(
            f"A TIRL header refers to an object that it does not define: "
            f"{value!r}."
        )
    return objects[key]


# ----------------------------------------------------------------------
#   FIELDS OF A NODE
# ----------------------------------------------------------------------


def _kind(node: tx.Any) -> str:
    """Return the type of a node, without the module of its class."""
    if not isinstance(node, dict) or not isinstance(node.get("type"), str):
        raise ParserContentError(
            "An object of a TIRL file is expected to have a type."
        )
    return node["type"].rpartition(".")[-1]


def _get(node: _Node, key: str) -> tx.Any:
    """Return a value that a node must have."""
    if not isinstance(node, dict) or node.get(key) is None:
        raise ParserContentError(f"An object of a TIRL file has no {key!r}.")
    return node[key]


def _option(node: _Node, key: str, default: tx.Any = None) -> tx.Any:
    """Return a value of the `metaparameters` of a node."""
    value = (node.get("metaparameters") or {}).get(key)
    return default if value is None else value


def _required(node: _Node, key: str) -> tx.Any:
    """Return a value that the `metaparameters` of a node must have."""
    value = _option(node, key)
    if value is None:
        raise ParserContentError(
            f"The metaparameters of a {_kind(node)} have no {key!r}."
        )
    return value


def _stored(node: _Node) -> tx.Any:
    """Return the parameters of a node as stored, possibly lazy.

    The parameters are a `ParameterVector`, which holds numbers, an array,
    or a list of one array.
    """
    values = _get(node, "parameters")
    if isinstance(values, dict):
        values = _get(values, "parameters")
    if isinstance(values, list):
        if len(values) == 1 and np.ndim(values[0]):
            values = values[0]
    if isinstance(values, list):
        values = np.asarray(values)
    return values


def _parameters(node: _Node, count: tx.Optional[int] = None) -> np.ndarray:
    """Return the parameters of a node as a vector of `count` floats."""
    try:
        values = np.asarray(to_numpy(_stored(node)), dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ParserContentError(
            f"The parameters of a {_kind(node)} are not numbers."
        ) from error
    values = values.reshape(-1)
    if count is not None and len(values) != count:
        raise ParserContentError(
            f"A {_kind(node)} is expected to have {count} parameters, not "
            f"{len(values)}."
        )
    return values


def _matrix(node: _Node) -> np.ndarray:
    """Return the matrix that a node stores, row after row."""
    shape = tuple(int(n) for n in _required(node, "shape"))
    return _parameters(node, math.prod(shape)).reshape(shape)


# ----------------------------------------------------------------------
#   LINEAR AND AFFINE TRANSFORMATIONS
# ----------------------------------------------------------------------


def _decode_translation(node: _Node) -> _Chain:
    return (_xforms.Translation(translation=_parameters(node)),)


def _decode_scale(node: _Node) -> _Chain:
    return (_xforms.Scaling(scale=_parameters(node)),)


def _decode_isoscale(node: _Node) -> _Chain:
    ndim = int(_required(node, "shape")[0])
    return (_xforms.Scaling(scale=np.repeat(_parameters(node, 1), ndim)),)


def _decode_linear(node: _Node) -> _Chain:
    return (_xforms.Linear(matrix=_matrix(node)),)


def _decode_affine(node: _Node) -> _Chain:
    return (_xforms.Affine(matrix=_matrix(node)),)


def _decode_identity(node: _Node) -> _Chain:
    return (_xforms.Identity(),)


def _decode_shear(node: _Node) -> _Chain:
    # The indices are those of NumPy: the rows, then the columns.
    rows, columns = _required(node, "indices")
    matrix = np.eye(*(int(n) for n in _required(node, "shape")))
    matrix[np.asarray(rows), np.asarray(columns)] = _parameters(node)
    return (_xforms.Linear(matrix=matrix),)


def _rotation(node: _Node, matrix: np.ndarray) -> _Chain:
    """Return a rotation around the `centre` of a node, or the origin."""
    centre = _option(node, "centre")
    if centre is None or not np.any(centre):
        return (_xforms.Linear(matrix=matrix),)
    centre = np.asarray(centre, dtype=np.float64)
    offset = centre - matrix @ centre
    return (_xforms.Affine(matrix=np.column_stack([matrix, offset])),)


def _decode_rotation_2d(node: _Node) -> _Chain:
    (angle,) = _parameters(node, 1)
    c, s = np.cos(angle), np.sin(angle)
    return _rotation(node, np.asarray([[c, -s], [s, c]]))


def _cross(axis: np.ndarray) -> np.ndarray:
    """Return the matrix of the cross product by an axis."""
    x, y, z = axis
    return np.asarray([[0, -z, y], [z, 0, -x], [-y, x, 0]])


def _decode_axis_angle(node: _Node) -> _Chain:
    # The Rodrigues formula. The parameters are the angle, then the axis.
    angle, *axis = _parameters(node, 4)
    c, s = np.cos(angle), np.sin(angle)
    matrix = c * np.eye(3) + (1 - c) * np.outer(axis, axis) + s * _cross(axis)
    return _rotation(node, matrix)


def _decode_euler(node: _Node) -> _Chain:
    order = _required(node, "order")
    axes = np.eye(3)
    matrix = np.eye(3)
    for name, angle in zip(order, _parameters(node, len(order))):
        if name not in ("x", "y", "z"):
            raise ParserContentError(
                f"The order of the angles of a {_kind(node)} names the axes "
                f"x, y and z, not {name!r}."
            )
        axis = axes["xyz".index(name)]
        c, s = np.cos(angle), np.sin(angle)
        matrix = matrix @ (
            c * np.eye(3) + (1 - c) * np.outer(axis, axis) + s * _cross(axis)
        )
    return _rotation(node, matrix)


def _decode_quaternion(node: _Node) -> _Chain:
    w, *vector = _parameters(node, 4)
    vector = np.asarray(vector)
    matrix = (
        (w**2 - vector @ vector) * np.eye(3)
        + 2 * np.outer(vector, vector)
        + 2 * w * _cross(vector)
    )
    return _rotation(node, matrix)


# ----------------------------------------------------------------------
#   CHAINS, DOMAINS AND IMAGES
# ----------------------------------------------------------------------


def _decode_chain(node: _Node) -> _Chain:
    chain = []
    for item in node.get("transformations") or ():
        chain.extend(_decode(item))
    return tuple(chain)


def _decode_direct(node: _Node) -> _Chain:
    ndim = int(_required(node, "ndim"))
    return (_xforms.CoordinateField(field=_values(_stored(node), (-1, ndim))),)


def _placement(node: _Node) -> _Chain:
    """Return the chain that maps the voxels of a domain to its space."""
    chain = []
    for key in ("internal", "external"):
        if node.get(key) is not None:
            chain.extend(_decode(node[key]))
    return tuple(chain)


def _shape(node: _Node) -> tx.Tuple[int, ...]:
    return tuple(int(n) for n in np.atleast_1d(_get(node, "shape")))


def _decode_domain(node: _Node) -> _Chain:
    shape = _shape(node)
    coordinates = node.get("coordinates")
    if coordinates is None:
        voxel = _systems.VoxelCoordinateSystem()
        grid = _xforms.CartesianField(shape=shape, input=voxel, output=voxel)
    else:
        # The domain is a list of points, which need not lie on a grid.
        grid = _xforms.CoordinateField(
            field=_values(coordinates, (math.prod(shape), -1))
        )
    return (grid, *_placement(node))


def _decode_image(node: _Node) -> _Chain:
    # The first layer has the native, highest resolution.
    layers = _get(_get(node, "resmgr"), "layers")
    return _decode(_get(layers[0], "domain"))


# ----------------------------------------------------------------------
#   DISPLACEMENT FIELDS
# ----------------------------------------------------------------------


def _values(stored: tx.Any, shape: tx.Tuple[int, ...]) -> ArrayProtocol:
    """Return a stored array in a new shape, in the backend of the setting.

    A NumPy array is made read-only, because an edit in place would
    change the record, which other objects may share.
    """
    if isinstance(stored, ArrayProxy):
        array = to_backend(stored)
    else:
        array = array_backend(stored).asarray(stored)
    try:
        array = array.reshape(shape)
    except ValueError as error:
        raise ParserContentError(
            f"An array of a TIRL file has shape {tuple(array.shape)}, which "
            f"does not match the shape {shape} of its object."
        ) from error
    if isinstance(array, np.ndarray):
        array = array.view()
        array.flags.writeable = False
    return array


def _grid_affine(domain: _Node) -> np.ndarray:
    """Return the homogeneous matrix that places the voxels of a domain."""
    if domain.get("coordinates") is not None:
        raise ParserNotImplementedError(
            "A TIRL displacement field is read only on a regular grid, and "
            "the domain of this one is a list of points."
        )
    ndim = len(_shape(domain))
    matrix = np.eye(ndim + 1)
    for xform in _placement(domain):
        if isinstance(xform, _xforms.Identity):
            continue
        if isinstance(xform, _FIELDS):
            raise ParserNotImplementedError(
                "A TIRL displacement field is read only when an affine "
                "places its grid, and a field places the grid of this one."
            )
        affine = xform.to(_xforms.Affine).homogeneous_matrix
        matrix = np.asarray(affine, dtype=np.float64) @ matrix
    if matrix.shape != (ndim + 1, ndim + 1):
        raise ParserNotImplementedError(
            f"The {ndim}-D grid of this TIRL displacement field lies in a "
            f"space of {len(matrix) - 1} dimensions, which is not supported."
        )
    return matrix


def _voxel_size(domain: _Node) -> np.ndarray:
    """Return the voxel size of a domain, which its first scaling holds."""
    chain = (domain.get("internal") or {}).get("transformations")
    first = _decode(chain[0]) if chain else ()
    if not first or not isinstance(first[0], _xforms.Scaling):
        raise ParserNotImplementedError(
            "The vectors of this TIRL displacement field are relative to "
            "the voxel size, but its domain does not start with a scaling."
        )
    return np.asarray(first[0].scale, dtype=np.float64)


def _decode_displacement(node: _Node) -> _Chain:
    domain = node.get("domain") or _required(node, "domain")
    shape = _shape(domain)
    ndim = len(shape)
    order = node.get("vectorder")
    if order is None:
        order = _option(node, "vectorder", range(ndim))
    order = [int(axis) for axis in order]
    if len(set(order)) != len(order) or not set(order) <= set(range(ndim)):
        raise ParserNotImplementedError(
            f"The vectors of a TIRL displacement field on a {ndim}-D grid "
            f"are read only when they lie along its axes, not along {order}."
        )
    mode = _option(node, "mode", "abs")
    if mode not in ("abs", "rel"):
        raise ParserNotImplementedError(
            f"Unknown mode of a TIRL displacement field: {mode!r}."
        )

    # The components are stored last, in the order of `vectorder`, and an
    # axis that is not listed has no displacement. The matrix `linear` puts
    # them in order, scales them, and turns them into voxels, at once.
    vox2world = _grid_affine(domain)
    try:
        world2vox = np.linalg.inv(vox2world)
    except np.linalg.LinAlgError as error:
        raise ParserContentError(
            "The affine that places the grid of a TIRL displacement field "
            "has no inverse."
        ) from error
    size = _voxel_size(domain) if mode == "rel" else np.ones(ndim)
    linear = (world2vox[:-1, :-1] * size)[:, order]

    vectors = _values(_stored(node), (*shape, len(order)))
    xp = array_backend(vectors)
    if vectors.dtype.kind != "f":
        vectors = vectors.astype(np.float64)
    # NumPy casts the matrix, because Dask ignores the `dtype` of `asarray`.
    linear = xp.asarray(linear.astype(vectors.dtype))
    field = xp.matmul(linear, vectors[..., None])[..., 0]
    voxel = _systems.VoxelCoordinateSystem()
    return (
        _xforms.Affine(matrix=world2vox[:-1], output=voxel),
        _xforms.DisplacementField(field=field, input=voxel, output=voxel),
        _xforms.Affine(matrix=vox2world[:-1], input=voxel),
    )


# ----------------------------------------------------------------------
#   DISPATCH
# ----------------------------------------------------------------------


_DECODERS: tx.Dict[str, _Decoder] = {
    "TxTranslation": _decode_translation,
    "TxScale": _decode_scale,
    "TxIsoScale": _decode_isoscale,
    "TxLinear": _decode_linear,
    "TxShear": _decode_shear,
    "TxRotation": _decode_linear,
    "TxRotation2D": _decode_rotation_2d,
    "TxAxisAngle": _decode_axis_angle,
    "TxEulerAngles": _decode_euler,
    "TxQuaternion": _decode_quaternion,
    "TxAffine": _decode_affine,
    "TxIdentity": _decode_identity,
    "TxDirect": _decode_direct,
    "TxDisplacementField": _decode_displacement,
    "Chain": _decode_chain,
    "Domain": _decode_domain,
    "TImage": _decode_image,
}
"""The function that decodes each type of node."""


def _decode(node: tx.Any) -> _Chain:
    """Decode a node into the transformations that it applies, in order."""
    kind = _kind(node)
    if kind not in _DECODERS:
        raise ParserNotImplementedError(
            f"TIRL objects of type {kind!r} are not supported."
        )
    return _DECODERS[kind](node)
