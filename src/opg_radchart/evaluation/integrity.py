"""Identity checks shared by splitting, prediction export and calibration.

Patient IDs must already be deidentified and globally namespaced. Checking
available keys cannot establish patient independence when IDs are missing.
"""
from __future__ import annotations


IDENTITY_FIELDS = ("patient_id", "leakage_group_id", "duplicate_group_id", "sha256", "image_sha256")


def identity_keys(image):
    keys = []
    image_id = image.get("image_id", image.get("id"))
    if image_id is None:
        raise ValueError("Every image requires an image_id or id")
    keys.append(("image_id", str(image_id)))
    for name in IDENTITY_FIELDS:
        value = image.get(name)
        if value is not None and str(value).strip():
            # Hash field aliases share one namespace.
            keys.append(("sha256" if name == "image_sha256" else name, str(value)))
    return keys


def assert_disjoint(partitions):
    """Reject repeated image IDs and any identity shared between partitions."""
    owners = {}
    n_images = {}
    for part, images in partitions.items():
        ids = set()
        for image in images:
            keys = identity_keys(image)
            if keys[0] in ids:
                raise ValueError(f"Duplicate image ID in {part}: {keys[0][1]}")
            ids.add(keys[0])
            for key in keys:
                if key in owners and owners[key] != part:
                    raise ValueError(f"Partition overlap via {key[0]} between {owners[key]} and {part}")
                owners[key] = part
        n_images[part] = len(images)
    return {"checked_fields": ["image_id", *IDENTITY_FIELDS], "n_images": n_images,
            "limitation": "Only supplied identities checked; missing patient IDs prevent proof of patient independence"}


def connected_image_groups(images):
    """Union ALL shared identities, including links crossing dataset sources."""
    parent = list(range(len(images)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    owners, ids = {}, set()
    for i, image in enumerate(images):
        keys = identity_keys(image)
        if keys[0] in ids:
            raise ValueError("Duplicate image ID in input")
        ids.add(keys[0])
        for key in keys:
            if key in owners:
                parent[find(i)] = find(owners[key])
            else:
                owners[key] = i
    groups = {}
    for i, image in enumerate(images):
        groups.setdefault(find(i), []).append(image)
    return list(groups.values())
