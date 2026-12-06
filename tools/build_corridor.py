"""Generate the original Mantis point/clip BSP29 fixture without game assets."""

from pathlib import Path
import struct


ROOM = ((-48, 288), (0, 116), (-64, 64))
BODY = ((-16, 16), (-24, 32), (-16, 16))


def silhouette(front, center):
    """World-space solid boxes for head, torso, arms, and legs."""
    return [
        ((front, front + 4), (58, 72), (center - 6, center + 6)),
        ((front, front + 4), (29, 58), (center - 9, center + 9)),
        ((front, front + 4), (31, 54), (center - 15, center - 10)),
        ((front, front + 4), (31, 54), (center + 10, center + 15)),
        ((front, front + 4), (0, 30), (center - 9, center - 2)),
        ((front, front + 4), (0, 30), (center + 2, center + 9)),
    ]


def contains_box(nodes, add_plane, bounds, inside, outside):
    """Return the root of a six-plane inside test."""
    for axis in reversed(range(3)):
        low, high = bounds[axis]
        nodes.append((add_plane(axis, -1, -high), inside, outside))
        upper = len(nodes) - 1
        nodes.append((add_plane(axis, 1, low), upper, outside))
        inside = len(nodes) - 1
    return inside


def make_tree(room, obstacles, add_plane, empty, solid):
    nodes = []
    interior = empty
    for obstacle in obstacles:
        interior = contains_box(nodes, add_plane, obstacle, solid, interior)
    root = contains_box(nodes, add_plane, room, interior, solid)
    return nodes, root


def transformed_bounds(bounds, room):
    if room:
        return tuple((low - body_low, high - body_high)
                     for (low, high), (body_low, body_high) in zip(bounds, BODY))
    return tuple((low - body_high, high - body_low)
                 for (low, high), (body_low, body_high) in zip(bounds, BODY))


def build():
    planes = []
    plane_ids = {}

    def add_plane(axis, sign, distance):
        key = (axis, sign, distance)
        if key not in plane_ids:
            normal = [0, 0, 0]
            normal[axis] = sign
            x, y, z = normal
            plane_ids[key] = len(planes)
            planes.append(struct.pack("<4fi", x, -z, y, distance, (0, 2, 1)[axis]))
        return plane_ids[key]

    obstacles = [
        box
        for front, center in [(80, 0), (144, 27), (210, -27)]
        for box in silhouette(front, center)
    ]
    point_nodes, point_root = make_tree(ROOM, obstacles, add_plane, empty=-2, solid=-1)
    clipnodes, clip_root = make_tree(
        transformed_bounds(ROOM, room=True),
        [transformed_bounds(box, room=False) for box in obstacles],
        add_plane, empty=-1, solid=-2,
    )
    entity_text = (
        b'{\n"classname" "worldspawn"\n}\n'
        b'{\n"classname" "info_player_start"\n"origin" "0 0 24.03125"\n"angle" "0"\n}\n\0'
    )
    leaves = [
        struct.pack("<ii6h2H4B", code, -1, *([0] * 12))
        for code in [-2, -1]
    ]
    model = struct.pack(
        "<9f7i", -48, -64, 0, 288, 64, 116, 0, 0, 0,
        point_root, clip_root, -1, -1, 1, 0, 0,
    )
    lumps = {
        0: entity_text,
        1: b"".join(planes),
        5: b"".join(struct.pack("<i2h8h", *node, *([0] * 8)) for node in point_nodes),
        9: b"".join(struct.pack("<i2h", *node) for node in clipnodes),
        10: b"".join(leaves),
        14: model,
    }
    offset = 124
    header = [struct.pack("<i", 29)]
    payload = []
    for index in range(15):
        data = lumps.get(index, b"")
        header.append(struct.pack("<ii", offset if data else 0, len(data)))
        payload.append(data)
        offset += len(data)
    return b"".join(header + payload)


if __name__ == "__main__":
    target = Path(__file__).resolve().parents[1] / "crates/mantis_lab/fixtures/training_corridor.bsp"
    target.write_bytes(build())
