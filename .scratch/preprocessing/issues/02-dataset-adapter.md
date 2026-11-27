# 02: Dataset adapter — PocImageDataset prep becomes one call

**What to build:** the PatchCore dataset's per-image prep becomes a prep call followed by
normalize-to-tensor: `__getitem__` calls the prep seam (`load_frame`) with the row, the
dataset's rotation flag, crop on and the dataset's input size as the square resize, then
applies the existing grayscale→3-channel ImageNet normalization. The dataset stops
re-deriving the crop from the raw columns and stops decoding/warping by hand — the crop
NaN sentinel and the rotation fallback are owned by the seam. A researcher fitting or
scoring through the dataset sees identical tensors: same decode, same warp, same crop,
same resize, same normalization — only the ownership moved. The constructor interface is
unchanged (signature untouched; `frame_w`/`frame_h` become inert — clamping is owned by
the seam through the framing dimensions — but are kept so no caller breaks). The module
docstring's prep-time-rule sentence points at the prep module instead of the scattered
adapters.

**Blocked by:** 01 (preprocessing module).

**Status:** resolved

- [x] `PocImageDataset.__getitem__`: prep via `load_frame(root/rel_path, row,
      rotation=self.rotation, crop=True, resize=self.size)` + existing normalize-to-tensor
      tail; constructor signature unchanged; no behavior change for any current caller
      (poc_image_loader, global fit path, scoring seam global path)
- [x] patchcore.py docstring updated: the prep-time rule sentence references the prep
      module; no other patchcore changes
- [x] A focused test proves the dataset path and the seam agree (a synthetic PNG in a
      temp dir: the dataset's returned tensor equals the normalized `load_frame` output),
      reusing the prior-art fake/fixture style
- [x] Full suite green via the direct command (see Comments)

## Comments

- Context: spec `.scratch/preprocessing/spec.md` (Solution + Implementation Decisions);
  ticket 01 for the seam's semantics; `patchcore.py` (PocImageDataset, poc_image_loader,
  MEAN/STD); glossary `GLOSSARY.md` (prep-time rule).
- Prior art for test style: `tests/test_scoring_seam.py` (CPU, synthetic PNGs,
  mini_pytest shim).
- Runtime: conda env `anomaly-poc`; suite via
  `/home/matteopiras/miniconda3/envs/anomaly-poc/bin/python tests/mini_pytest.py tests`.
- Resolved (implementer, ticket 02): `PocImageDataset.__getitem__` is one prep call (`load_frame(root/rel_path, row, rotation=self.rotation, crop=True, resize=self.size)`) + the existing normalize-to-tensor tail; constructor signature unchanged (`frame_w`/`frame_h` kept, now inert — clamping owned by the seam); module docstring points at `preprocessing.load_frame`. New `tests/test_dataset_prep.py`: dataset tensor == normalized seam output (NaN-crop and registered-crop rows), rotation flag reaches the seam, constructor dims inert. Suite: 45 passed / 0 failed (×4 runs), green after the integration merge. Red-first held via the inertness test against the old clamping.
