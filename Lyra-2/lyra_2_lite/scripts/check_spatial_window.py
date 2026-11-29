"""Run a CUDA eviction-and-return experiment with a synthetic RGBA voxel scene."""

import hashlib
from itertools import product

import torch


class SpatialWindow:
    def __init__(self, width=4, chunk_size=16):
        self.width = width
        self.slots = torch.zeros(
            (width, width, width, chunk_size, chunk_size, chunk_size, 4),
            dtype=torch.uint8,
            device="cuda",
        )
        self.resident = set()
        self.dirty = set()
        self.saved = {}

    def _slot(self, key):
        return self.slots[tuple(coord % self.width for coord in key)]

    def chunk(self, key):
        if key not in self.resident:
            raise KeyError(key)
        return self._slot(key)

    def put(self, key, data):
        self.chunk(key).copy_(data)
        self.dirty.add(key)

    def move(self, origin):
        axes = [range(start, start + self.width) for start in origin]
        wanted = set(product(*axes))
        leaving = self.resident - wanted
        entering = wanted - self.resident
        # Finish writeback before reusing any slots. Copies are synchronous.
        for key in leaving & self.dirty:
            self.saved[key] = self._slot(key).cpu()
        self.dirty.difference_update(leaving)
        for key in entering:
            slot = self._slot(key)
            if key in self.saved:
                slot.copy_(self.saved[key])
            else:
                slot.zero_()
        self.resident = wanted
        return len(leaving), len(entering)


def digest(tensor):
    return hashlib.sha256(tensor.cpu().numpy().tobytes()).hexdigest()


def mug_chunk():
    # A hollow red cup with a handle and opaque base, in an empty chunk.
    mug = torch.zeros((16, 16, 16, 4), dtype=torch.uint8)
    red = torch.tensor([202, 37, 48, 255], dtype=torch.uint8)
    mug[3:12, 4:12, 3:10] = red
    mug[4:12, 5:11, 4:9] = 0
    mug[5:10, 7:9, 10:13] = red
    mug[6:9, 7:9, 10:12] = 0
    return mug


def run():
    window = SpatialWindow()
    home = (0, 0, 0)
    neighbor = (1, 0, 0)
    window.move(home)
    mug = mug_chunk()
    expected = digest(mug)
    window.put(home, mug)
    del mug
    window.put(neighbor, torch.full_like(window.chunk(neighbor), 73))
    neighbor_slot = window.chunk(neighbor).data_ptr()
    mug_slot = window.chunk(home).data_ptr()

    leaving, entering = window.move((1, 0, 0))
    assert (leaving, entering) == (16, 16)
    assert home not in window.resident and digest(window.saved[home]) == expected
    assert window.chunk(neighbor).data_ptr() == neighbor_slot
    assert (window.chunk(neighbor) == 73).all().item()
    replacement = (4, 0, 0)
    assert window.chunk(replacement).data_ptr() == mug_slot
    assert not window.chunk(replacement).any().item()
    window.put(replacement, torch.full_like(window.chunk(replacement), 161))

    # Cross the entire original window, then return via negative world coords.
    for origin in [(5, 0, 0), (5, -2, 1), (-1, -1, -1), home]:
        window.move(origin)
    assert digest(window.chunk(home)) == expected
    assert (window.chunk(neighbor) == 73).all().item()
    assert (window.saved[replacement] == 161).all().item()
    print(f"GPU: {torch.cuda.get_device_name()}")
    print(f"GPU voxel payload: {window.slots.nbytes:,} bytes")
    print(f"One-chunk scroll: {leaving} left, {entering} entered, 48 stayed")
    print(f"Restored mug SHA-256: {expected}")


if __name__ == "__main__":
    run()
