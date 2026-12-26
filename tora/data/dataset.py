import os
import glob
import hashlib
import logging
from concurrent.futures import ThreadPoolExecutor

import h5py
import numpy as np
import trimesh
from trimesh.exchange.ply import load_ply
from torch.utils.data import Dataset

from .transform import sample_points_poisson, center_pcd, rotate_pcd, pad_data

logger = logging.getLogger("Data")


def _load_mesh_from_h5(group, part_name):
    """Load one mesh part from an HDF5 group."""
    sub_grp = group[part_name]
    verts = np.array(sub_grp["vertices"][:])
    norms = np.array(sub_grp["normals"][:]) if "normals" in sub_grp else None
    faces = np.array(sub_grp["faces"][:]) if "faces" in sub_grp else np.array([])
    return trimesh.Trimesh(vertices=verts, faces=faces, vertex_normals=norms, process=False)

def _load_mesh_from_ply(ply_path):
    """Load a mesh from a PLY file."""
    with open(ply_path, "rb") as f:
        ply_data = load_ply(f)
    verts = ply_data["vertices"]
    norms = ply_data["vertex_normals"] if "vertex_normals" in ply_data else None
    faces = ply_data["faces"] if "faces" in ply_data else None
    return trimesh.Trimesh(vertices=verts, vertex_normals=norms, faces=faces, process=False)


class PointCloudDataset(Dataset):
    """Dataset class for multi-part point clouds and apply part-level augmentation."""

    # The convention the shipped synthetic data uses: per object, max|v| = 0.5.
    NORMALIZED_MAX_ABS = 0.5

    def __init__(
        self,
        split: str = "train",
        data_path: str = "data.hdf5",
        dataset_name: str = "",
        up_axis: str = "y",
        min_parts: int = 2,
        max_parts: int = 64,
        anchor_free: bool = True,
        num_points_to_sample: int = 5000,
        min_points_per_part: int = 20,
        random_scale_range: tuple[float, float] | None = None,
        multi_anchor: bool = False,
        limit_val_samples: int = 0,
        min_dataset_size: int = 0,
        num_threads: int = 2,
        disable_augmentation: bool = False,
        normalize_object_scale: bool = False,
        scale_multiplier: float = 1.0,
        omit_rank: int | None = None,
        anchor_part: int | list[int] | None = None,
        presentation_seed: int | None = None,
        whole_pot_path: str | None = None,
    ):
        super().__init__()
        self.split = split
        self.data_path = data_path
        self.dataset_name = dataset_name
        self.up_axis = up_axis.lower()
        self.min_parts = min_parts
        self.max_parts = max_parts
        self.anchor_free = anchor_free
        self.num_points_to_sample = num_points_to_sample
        self.min_points_per_part = min_points_per_part
        self.random_scale_range = random_scale_range
        self.multi_anchor = multi_anchor
        self.limit_val_samples = limit_val_samples
        self.min_dataset_size = min_dataset_size
        self.disable_augmentation = disable_augmentation
        self.normalize_object_scale = normalize_object_scale
        self.scale_multiplier = scale_multiplier

        # Absence, deliberately. `omit_rank` = k drops the fragment with the k-th
        # LARGEST surface area before any points are sampled, so the object is
        # loaded exactly as a genuinely incomplete pot would be: the lost sherd is
        # not in the mesh set at all.
        #
        # Rank 1 is refused. The anchor is `argmax(counts)` and counts rise
        # monotonically with area, so rank 1 IS the anchor; dropping it would hand
        # the model a different starting fragment and that is a different task, not
        # a missing-piece test.
        #
        # NOTE, and it is the reason this is a knob and not a gate: removing a mesh
        # necessarily disturbs the fragments that remain. The 5000-point budget is
        # shared out by area over the TOTAL area (_sample_points), the pot is
        # re-centred on its new centre of mass, and it is re-normalised by its new
        # max|v|. The kept fragments are therefore re-sampled, not preserved. That
        # cannot be asserted away; scripts/check_fragment_omission.py MEASURES it
        # instead, and the experiment is designed so the effect must beat it.
        self.omit_rank = omit_rank
        if omit_rank is not None and omit_rank < 2:
            raise ValueError(
                f"omit_rank={omit_rank}: rank 1 is the largest fragment, which is the "
                "anchor. Dropping it changes which fragment the model is given as "
                "already-seated, so it tests something else. Use rank >= 2."
            )

        # Which fragment is held at its true pose, by its index in the stored part
        # order (the order of `points_per_part` in a saved cloud). None = the
        # largest, which is the only choice the model ever saw in training -- so a
        # different anchor is out of distribution, and a result with one must be
        # read with that in mind. Exists to test whether fragments that touch the
        # held fragment are placed better because they touch it
        # (.scratch/anchor-choice/). Refused with omit_rank: dropping a mesh
        # renumbers the parts, so the index would name a different sherd.
        self.anchor_part = anchor_part
        if anchor_part is not None and omit_rank is not None:
            raise ValueError("anchor_part and omit_rank together: omission renumbers parts")

        # Paired presentations (pr-workspace wear-beyond-juglet 19, U3). None (default) = the
        # original behaviour: points, input turns and point order come from the global numpy
        # state, drawn in a thread pool, so a draw seed does not fix them and two models given
        # the same seed see different inputs. An int = every random choice for one object (the
        # points sampled, each sherd's input turn, the point order) is drawn from a numpy state
        # seeded by (presentation_seed, object name) alone, in one thread and a fixed order, so
        # every model and every run given that seed is handed byte-identical inputs. The global
        # numpy state is not touched. Seeds are passed explicitly to trimesh and scipy, because neither
        # is guaranteed to read numpy's global state (trimesh 5 keeps its own generator).
        # Test/predict only (datamodule.py).
        self.presentation_seed = presentation_seed

        # The whole pot's frame (pr-workspace wear-beyond-juglet 20, U3, bears on U4). None
        # (default) = as before: the object is centred on the mean of the points sampled on the
        # sherds it is GIVEN and divided by their half-span, so a pot with sherds missing is
        # stretched to fill a whole pot's box and `scales` (a network input) says so. A path to
        # the HDF5 of the COMPLETE pots (round 2's csc_whole20_<set>.hdf5: same cards, same frame,
        # every sherd) = the given sherds are centred and scaled by the WHOLE pot instead: the
        # whole pot is sampled exactly as a complete object would be (same budget, same seeds),
        # its mean and half-span are taken, and the kept sherds' own points (sampled as usual) are
        # placed in that frame. Kept sherds keep their true size; `scales` is the whole pot's.
        # On a complete pot (whole file = the given file) both samplings are the same draw, so
        # inputs and `scales` are byte-identical to the option off. Needs presentation_seed (an
        # unseeded draw cannot be repeated), refuses omit_rank and the unit knobs, and fails
        # loudly on a pot the whole file does not hold.
        self.whole_pot_path = whole_pot_path
        self._whole_h5 = None
        self._whole_h5_pid = None
        self._h5_file, self._pool = None, None   # set again below; here so __del__ works if we refuse
        if whole_pot_path is not None:
            if presentation_seed is None:
                raise ValueError("whole_pot_path needs presentation_seed: the whole pot is resampled with the same seeds")
            if omit_rank is not None or normalize_object_scale or scale_multiplier != 1.0:
                raise ValueError("whole_pot_path with omit_rank / normalize_object_scale / scale_multiplier is not defined")
            if not os.path.isfile(whole_pot_path):
                raise FileNotFoundError(f"whole_pot_path {whole_pot_path} does not exist")

        self.use_folder = os.path.isdir(self.data_path)
        self._num_threads = num_threads
        self._pool = None
        self._pool_pid = None
        self._h5_file = None

        self.min_part_count = self.max_parts + 1
        self.max_part_count = 0
        self.fragments = self._build_fragment_list()
        logger.info(
            f"| {self.dataset_name:16s} | {self.split:8s} | {len(self.fragments):8d} "
            f"| [{int(self.min_part_count):2d}, {int(self.max_part_count):2d}] |"
        )

    @property
    def pool(self):
        """A thread pool belonging to THIS process, built on first use.

        It used to be built in __init__, which happens in the parent before
        the DataLoader forks its workers. fork() copies only the calling
        thread, so every worker inherited an executor whose worker threads
        do not exist in that process -- and then ran shutdown() on it at
        exit, joining thread ids that were never valid there. Job 29825847
        died that way at the end of its first training epoch:
        'pthread_join failed: Invalid argument', once per worker, then
        'DataLoader worker killed by signal: Aborted'.

        Keyed on the pid rather than merely lazy, because a lazily built
        pool would still be inherited by any worker forked after the first
        batch. Same reasoning as the _h5_file handle just above.
        """
        pid = os.getpid()
        if self._pool is None or self._pool_pid != pid:
            self._pool = ThreadPoolExecutor(max_workers=self._num_threads)
            self._pool_pid = pid
        return self._pool

    def __len__(self):
        return len(self.fragments)

    def __getitem__(self, index):
        """Get a sample from the dataset.

        Returns:
            A dictionary containing:
            - index (int): the index of the fragment
            - name (str): the name of the fragment
            - overlap_threshold (float): the overlap threshold
            - dataset_name (str): the name of the dataset
            - num_parts (int): the number of parts

            - pointclouds (N, 3) float32: Transformed point clouds.
            - pointclouds_gt (N, 3) float32: Assembled point clouds (ground truth).
            - pointclouds_normals (N, 3) float32: Transformed point cloud normals.
            - pointclouds_normals_gt (N, 3) float32: Assembled point cloud normals (ground truth).
            - rotations (P, 3, 3) float32: Rotation matrices.
            - translations (P, 3) float32: Translation vectors.
            - points_per_part (P) int64: Number of points per part.
            - scales (1, ) float32: Scale of the point clouds.
            - anchor_parts (P) bool: Boolean array indicating anchor parts.
            - anchor_indices (N, ) bool: Boolean array indicating anchor points.
            - init_rotation (3, 3) float32: Initial rotation matrix of the pointclouds_gt, used for recovering the original data.

        Note:
            - For arrays rotations, translations, points_per_part, scale, anchor_part:
               - The first dimension is the maximum number of parts P.
               - We pad zeros to the array to make it of shape (P, ...).

            - For arrays pointclouds, pointclouds_gt, pointclouds_normals, pointclouds_normals_gt:
               - The first dimension is the number of points N.
               - We stack all parts into a single array.
               - The points_per_part can be used to unpack them.

            - The rotations and translations are followed by:
                pointclouds_gt[st:ed] = pointclouds[st:ed] @ rotations[i].T + translations[i]
        """

        frag = self.fragments[index]
        if self.presentation_seed is None:
            return self._load_and_transform(frag, index)
        seed = self.object_seed(self.presentation_seed, frag)
        try:
            frame = None
            if self.whole_pot_path is not None:
                self._rs = np.random.RandomState(seed)
                frame = self._whole_pot_frame(frag)
            self._rs = np.random.RandomState(seed)   # the given sherds: the same seeds again
            return self._load_and_transform(frag, index, frame)
        finally:
            self._rs = None

    def _whole_pot_frame(self, frag: str) -> tuple[np.ndarray, float]:
        """Centre and half-span of the whole pot `frag` belongs to, measured exactly as
        _transform measures a complete object: the mean of the sampled points, then the largest
        |coordinate| after the y-up turn."""
        if self._whole_h5 is None or self._whole_h5_pid != os.getpid():   # one handle per process
            self._whole_h5 = h5py.File(self.whole_pot_path, "r", libver='latest', swmr=True)
            self._whole_h5_pid = os.getpid()
        card = frag.split("/")[-1]
        hits = [k for k in self._whole_h5.keys() if k != "data_split" and card in self._whole_h5[k]]
        if len(hits) != 1:
            raise KeyError(f"whole_pot_path {self.whole_pot_path}: pot {card} found {len(hits)} times, need 1")
        group = self._whole_h5[hits[0]][card]
        if "pieces" in group:
            group = group["pieces"]
        meshes = [_load_mesh_from_h5(group, p) for p in sorted(group.keys())]
        pcs, pns, _ = self._sample_points(meshes)
        pts = np.concatenate(pcs)
        centre = np.mean(pts, axis=0)
        up, _ = self._make_y_up(pts - centre, np.concatenate(pns))
        return centre, float(np.max(np.abs(up)))

    @staticmethod
    def object_seed(presentation_seed: int, name: str) -> int:
        """The numpy seed for one object's presentation: stable across processes, runs and
        models (sha256, not Python's salted hash), different for every object."""
        h = hashlib.sha256(f"{int(presentation_seed)}|{name}".encode()).digest()
        return int.from_bytes(h[:4], "little")

    @property
    def _rng(self):
        """Where this object's random numbers come from: numpy's global state as before, or
        the object's own seeded state when presentations are paired."""
        return np.random if getattr(self, "_rs", None) is None else self._rs

    def _map(self, fn, items):
        """The thread pool, or a plain in-order loop when presentations are paired: threads
        drawing from one numpy state take their numbers in whatever order they are scheduled."""
        if self.presentation_seed is None:
            return list(self.pool.map(fn, items))
        return [fn(x) for x in items]

    def _load_and_transform(self, frag, index, frame=None):
        if self.use_folder:
            sample = self._load_from_folder(frag, index)
        else:
            sample = self._load_from_h5(frag, index)
        sample["whole_pot_frame"] = frame
        return self._transform(sample)

    def _get_h5_file(self):
        if self._h5_file is None:
            self._h5_file = h5py.File(self.data_path, "r", libver='latest', swmr=True)
        return self._h5_file

    def _can_omit(self, count: int) -> bool:
        """Can this object lose its rank-`omit_rank` fragment and still be a task?

        Two reasons to say no, and both must EXCLUDE the object rather than run it
        whole: an object that silently kept all its fragments inside a "one dropped"
        run would be a control arm hiding in the treatment arm.

          * fewer fragments than the rank asked for -- there is no k-th largest;
          * only two fragments -- dropping one leaves a single sherd and nothing
            to assemble.

        `min_parts` is deliberately NOT applied to the post-drop count. It is a
        corpus filter for training, not a statement about what can be assembled,
        and applying it here would quietly delete the small pots (3 fragments)
        that this experiment most wants.
        """
        return count >= self.omit_rank and count - 1 >= 2

    def _build_fragment_list(self) -> list[str]:
        """Read and filter fragment keys from hdf5 or folder."""
        if self.use_folder:
            split_file = os.path.join(self.data_path, "data_split", f"{self.split}.txt")
            with open(split_file, 'r') as f:
                frags = [line.strip() for line in f if line.strip()]
            fragments = []
            for frag in frags:
                parts = glob.glob(
                    os.path.join(self.data_path, frag, "*.ply")
                )
                n_parts = len(parts)
                if self.omit_rank is not None and not self._can_omit(n_parts):
                    continue
                if self.min_parts <= n_parts <= self.max_parts:
                    self.min_part_count = min(self.min_part_count, n_parts)
                    self.max_part_count = max(self.max_part_count, n_parts)
                    fragments.append(frag)
            return fragments

        elif self.data_path.endswith('.hdf5'):
            h5 = self._get_h5_file()
            raw = h5["data_split"][self.dataset_name][self.split]
            frags = [r.decode() for r in raw[:]]
            fragments = []
            for name in frags:
                try:
                    group = h5[name]
                    if "pieces" in group:
                        group = group["pieces"]
                    count = len(group.keys())
                    if self.omit_rank is not None and not self._can_omit(count):
                        continue
                    if self.min_parts <= count <= self.max_parts:
                        self.min_part_count = min(self.min_part_count, count)
                        self.max_part_count = max(self.max_part_count, count)
                        fragments.append(name)
                except KeyError:
                    continue

        else:
            raise ValueError(
                f"Invalid data path: {self.data_path}. Please provide a folder path or a .hdf5 file."
            )

        # limit or upsample
        if self.limit_val_samples > 0 and len(fragments) > self.limit_val_samples:
            step = len(fragments) // self.limit_val_samples
            fragments = fragments[::step]

        if self.min_dataset_size > 0 and len(fragments) < self.min_dataset_size:
            reps = -(-self.min_dataset_size // len(fragments))
            fragments = fragments * reps

        return fragments

    def _omit_fragment(self, meshes: list, parts: list) -> tuple[list, list, str | None]:
        """Drop the k-th largest fragment, or nothing when omit_rank is None.

        Ranking is by surface area because that is what decides the anchor and the
        point budget; ties break on the sorted part key so the choice is repeatable.
        """
        if self.omit_rank is None:
            return meshes, parts, None
        order = sorted(range(len(meshes)), key=lambda i: (-meshes[i].area, parts[i]))
        if self.omit_rank > len(order):
            raise ValueError(
                f"omit_rank={self.omit_rank} but this object has only {len(order)} "
                "fragments; it should have been filtered out of the fragment list."
            )
        drop = order[self.omit_rank - 1]
        dropped = parts[drop]
        keep = [i for i in range(len(meshes)) if i != drop]
        return [meshes[i] for i in keep], [parts[i] for i in keep], dropped

    def _load_from_h5(self, name: str, index: int) -> dict:
        group = self._get_h5_file()[name]
        if "pieces" in group:
            group = group["pieces"]
        parts = sorted(list(group.keys()))
        meshes = list(self.pool.map(lambda p: _load_mesh_from_h5(group, p), parts))
        meshes, parts, dropped = self._omit_fragment(meshes, parts)
        pcs, pns, thr = self._sample_points(meshes)
        return {
            "index": index,
            "name": name,
            "num_parts": len(parts),
            "pointclouds_gt": pcs,
            "pointclouds_normals_gt": pns,
            "overlap_threshold": thr,
            "omitted_fragment": dropped,
        }

    def _load_from_folder(self, frag: str, index: int) -> dict:
        folder = os.path.join(self.data_path, frag)
        ply_files = sorted(glob.glob(os.path.join(folder, "*.ply")))
        meshes = [_load_mesh_from_ply(p) for p in ply_files]
        meshes, ply_files, dropped = self._omit_fragment(meshes, ply_files)
        pcs, pns, overlap_thr = self._sample_points(meshes)
        return {
            "index": index,
            "name": frag,
            "pointclouds_gt": pcs,
            "pointclouds_normals_gt": pns,
            "overlap_threshold": overlap_thr,
            "num_parts": len(meshes),
            "omitted_fragment": dropped,
        }

    def _sample_points(self, meshes: list[trimesh.Trimesh]) -> tuple[list[np.ndarray], list[np.ndarray], float]:
        """Sample points (and normals) from meshes."""

        # Handle non-mesh dataset (e.g., ModelNet)
        if not hasattr(meshes[0], "faces") or any(m.faces.shape[0] == 0 for m in meshes):
            pcs, pns = [], []
            n_parts = len(meshes)
            for m in meshes:
                cnt = self.num_points_to_sample // n_parts
                idx = self._rng.choice(len(m.vertices), cnt, replace=True)
                pcs.append(m.vertices[idx])
                pns.append(
                    m.vertex_normals[idx] if m.vertex_normals is not None else np.zeros((cnt, 3))
                )
            overlap_thr = 0.05  # TODO: move to config
            return pcs, pns, overlap_thr

        # Allocate sampling counts by area
        areas = np.array([m.area for m in meshes])
        total_area = areas.sum()
        base = self.min_points_per_part

        remaining_points = self.num_points_to_sample - base * len(meshes)
        counts = (base + (remaining_points * (areas / total_area)).astype(int)).tolist()
        diff = self.num_points_to_sample - sum(counts)
        counts[np.argmax(counts)] += diff

        # Paired presentations: one sampling seed per sherd, drawn in part order before any
        # sampling, so the threads' order cannot matter. Unpaired: None, as before.
        if getattr(self, "_rs", None) is None:
            seeds = [None] * len(meshes)
        else:
            seeds = [int(s) for s in self._rs.randint(0, 2**31 - 1, size=len(meshes))]

        def _proc_mesh(args):
            mesh, cnt, seed = args
            pts, fidx = sample_points_poisson(mesh, cnt, seed=seed)
            if len(pts) < cnt:
                extra, eidx = (trimesh.sample.sample_surface(mesh, cnt - len(pts)) if seed is None
                               else trimesh.sample.sample_surface(mesh, cnt - len(pts), seed=seed + 1))
                pts = np.vstack((pts, extra))
                fidx = np.concatenate((fidx, eidx))
            return pts[:cnt], mesh.face_normals[fidx[:cnt]]

        sampled = self._map(_proc_mesh, list(zip(meshes, counts, seeds)))
        pcs, pns = zip(*sampled)
        overlap_thr = np.sqrt(2 * total_area / self.num_points_to_sample + 1e-4)
        return list(pcs), list(pns), overlap_thr

    def _make_y_up(self, pts_gt: np.ndarray, pns_gt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """A simple transform to change the up axis of the point cloud.

        Args:
            pts_gt: Point cloud coordinates of shape (N, 3).
            pns_gt: Point cloud normals of shape (N, 3).

        Returns:
            pts_gt: Point cloud coordinates of shape (N, 3).
            pns_gt: Point cloud normals of shape (N, 3).
        """
        if self.up_axis == "y":
            return pts_gt, pns_gt
        elif self.up_axis == "z":
            return pts_gt[:, [0, 2, 1]], pns_gt[:, [0, 2, 1]]
        elif self.up_axis == "x":
            return pts_gt[:, [1, 0, 2]], pns_gt[:, [1, 0, 2]]
        else:
            raise ValueError(f"Invalid up axis: {self.up_axis}")

    def _transform(self, data: dict) -> dict:
        """Apply scaling, rotation, centering, shuffling, and padding."""

        pcs_gt = data["pointclouds_gt"]
        pns_gt = data["pointclouds_normals_gt"]
        n_parts = data["num_parts"]

        counts = np.array([len(pc) for pc in pcs_gt])
        offsets = np.concatenate([[0], np.cumsum(counts)])
        pts_gt = np.concatenate(pcs_gt)
        normals_gt = np.concatenate(pns_gt)

        # Use the largest part as the anchor part, unless one or more are named.
        # With a list, every named part is held the same way the single anchor
        # is (true orientation in the input, clamped to its true pose by the
        # sampler); anchor_idx is the first, which is what the evaluator and the
        # anchor-fixed asserts below key on.
        anchor = np.zeros(self.max_parts, bool)
        if self.anchor_part is None:
            anchor_idx = np.argmax(counts)
            anchor[anchor_idx] = True
        else:
            named = [int(i) for i in np.atleast_1d(list(self.anchor_part) if not isinstance(self.anchor_part, int) else self.anchor_part)]
            if not named or any(not 0 <= i < n_parts for i in named) or len(set(named)) != len(named):
                raise ValueError(f"anchor_part={self.anchor_part}, object has {n_parts} parts")
            anchor_idx = named[0]
            anchor[named] = True

        # Global centering: on the given sherds' own mean, or on the whole pot's (whole_pot_path)
        frame = data.get("whole_pot_frame")
        if frame is None:
            pts_gt, centre = center_pcd(pts_gt)
        else:
            pts_gt = pts_gt - frame[0]
            centre = frame[0]

        # Rotate point clouds to y-up
        pts_gt, normals_gt = self._make_y_up(pts_gt, normals_gt)

        # Restate the object in different physical units, if asked.
        #
        # `scales` is NOT only metric bookkeeping: tora.py passes it into the
        # flow model at every denoising step, and PointCloudEncodingManager
        # turns it into a sinusoidal code attached to all N points
        # (flow_model/embedding.py). Breaking Bad objects arrive at max|v| =
        # 0.5, so with random_scale_range the model has only ever seen scales
        # in ~[0.375, 0.625]. The real Fractura subsets are stored in
        # millimetres and arrive at 24-120 -- two orders of magnitude outside
        # that, into the sinusoids' aliasing regime.
        #
        # Both knobs below multiply the geometry BEFORE the [-1, 1]
        # normalization, which is exactly what saving the scan in other units
        # would do: the coordinates the network sees are unchanged, and only
        # `scales` moves. scripts/check_scale_conditioning.py asserts that.
        # Defaults are inert, so no existing run changes.
        if self.normalize_object_scale:
            pts_gt = pts_gt * (self.NORMALIZED_MAX_ABS / max(np.max(np.abs(pts_gt)), 1e-12))
        if self.scale_multiplier != 1.0:
            pts_gt = pts_gt * self.scale_multiplier

        # Scale point clouds to [-1, 1] and apply random scaling
        scale = np.max(np.abs(pts_gt)) if frame is None else frame[1]
        if self.random_scale_range is not None and not self.disable_augmentation:
            scale *= self._rng.uniform(*self.random_scale_range)
        pts_gt /= scale

        # Initial global rotation to remove the pose prior (e.g., y-up) during training
        if self.split == "train" and not self.disable_augmentation:
            pts_gt, normals_gt, init_rot = rotate_pcd(pts_gt, normals_gt, random_state=getattr(self, "_rs", None))
        else:
            init_rot = np.eye(3)

        pts, normals = pts_gt.copy(), normals_gt.copy()

        def _proc_part(i):
            """Process one part: center, rotate, and shuffle."""
            st, ed = offsets[i], offsets[i+1]

            # Center and rotate the part.
            # In anchor-free mode (default):
            #     - Center all parts including the anchor part.
            #     - Additionally randomly rotate the non-anchor parts. Anchor part keeps its orientation from the initial global rotation.
            #
            # In anchor-fixed mode (align with GARF):
            #     - Only center and additionally randomly rotate the non-anchor parts.
            #     * Note: In anchor-fixed mode, the anchor part's pose in the CoM frame of the GT point cloud is given.

            if self.anchor_free:
                part, trans = center_pcd(pts_gt[st:ed])
                if not anchor[i]:
                    part, norms, rot = rotate_pcd(part, normals_gt[st:ed], random_state=getattr(self, "_rs", None))
                else:
                    rot = np.eye(3)
                    norms = normals_gt[st:ed]
            else:
                if not anchor[i]:
                    part, trans = center_pcd(pts_gt[st:ed])
                    part, norms, rot = rotate_pcd(part, normals_gt[st:ed], random_state=getattr(self, "_rs", None))
                else:
                    part = pts_gt[st:ed]
                    trans = np.zeros(3)
                    rot = np.eye(3)
                    norms = normals_gt[st:ed]

            # Random shuffle point order
            _order = self._rng.permutation(len(part))
            pts[st: ed] = part[_order]
            normals[st: ed] = norms[_order]
            pts_gt[st:ed] = pts_gt[st:ed][_order]
            normals_gt[st:ed] = normals_gt[st:ed][_order]
            return rot, trans

        results = self._map(_proc_part, range(n_parts))
        rots, trans = zip(*results)

        # Padding to max_parts
        pts_per_part = pad_data(counts, self.max_parts)
        rots = pad_data(np.stack(rots), self.max_parts)
        trans = pad_data(np.stack(trans), self.max_parts)

        # In anchor-fixed mode (align with GARF), the anchor's motion is fixed.
        if not self.anchor_free:
            assert np.allclose(rots[anchor_idx], np.eye(3)), f"rots[anchor_idx] is not the identity matrix: {rots[anchor_idx]}"
            assert np.allclose(trans[anchor_idx], np.zeros(3)), f"trans[anchor_idx] is not the zero vector: {trans[anchor_idx]}"

            # Select extra parts if multi_anchor is enabled
            if self.multi_anchor and n_parts > 2 and self._rng.rand() > 1 / n_parts:
                candidates = counts[:n_parts] > self.num_points_to_sample * 0.05
                candidates[anchor_idx] = False
                if candidates.any():
                    extra_n = self._rng.randint(
                        1, min(candidates.sum() + 1, n_parts - 1)
                    )
                    extra_idx = self._rng.choice(
                        np.where(candidates)[0], extra_n, replace=False
                    )
                    anchor[extra_idx] = True
                    rots[extra_idx] = np.eye(3)
                    trans[extra_idx] = np.zeros(3)

        # Broadcast anchor flag to a per-point boolean mask
        anchor_mask = np.zeros(self.num_points_to_sample, bool)
        for i in range(n_parts):
            if anchor[i]:
                st, ed = offsets[i], offsets[i + 1]
                anchor_mask[st:ed] = True

        results = {}
        for key in ["index", "name", "overlap_threshold"]:
            results[key] = data[key]

        results["dataset_name"] = self.dataset_name
        results["omitted_fragment"] = data.get("omitted_fragment") or ""
        results["num_parts"] = n_parts
        results["pointclouds"] = pts.astype(np.float32)
        results["pointclouds_gt"] = pts_gt.astype(np.float32)
        results["pointclouds_normals"] = normals.astype(np.float32)
        results["pointclouds_normals_gt"] = normals_gt.astype(np.float32)
        results["rotations"] = rots.astype(np.float32)
        results["translations"] = trans.astype(np.float32)
        results["points_per_part"] = pts_per_part.astype(np.int64)
        results["scales"] = np.array(scale, dtype=np.float32)
        results["anchor_parts"] = anchor.astype(bool)
        results["anchor_indices"] = anchor_mask.astype(bool)
        results["init_rotation"] = init_rot.astype(np.float32)

        # Inverse of x_cloud = P (x - centre) / scale: x = scale * P^T x_cloud + centre.
        # NaN when a scale knob that this matrix does not account for is in use.
        cloud_to_units = np.full((4, 4), np.nan, dtype=np.float64)
        if not self.normalize_object_scale and self.scale_multiplier == 1.0:
            cloud_to_units = np.zeros((4, 4), dtype=np.float64)
            if self.up_axis == "y":
                P = np.eye(3, dtype=np.float64)
            elif self.up_axis == "z":
                P = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
            elif self.up_axis == "x":
                P = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            else:
                raise ValueError(f"Invalid up axis: {self.up_axis}")
            cloud_to_units[:3, :3] = float(scale) * P.T
            cloud_to_units[:3, 3] = np.asarray(centre, dtype=np.float64)
            cloud_to_units[3, 3] = 1.0
        results["cloud_to_units"] = cloud_to_units

        return results

    def __del__(self):
        if self._h5_file is not None:
            self._h5_file.close()
        # Only shut down a pool this process actually created. Touching
        # self.pool here would BUILD one during interpreter teardown.
        if self._pool is not None and self._pool_pid == os.getpid():
            self._pool.shutdown()


if __name__ == "__main__":
    ds = PointCloudDataset(
        split="train",
        data_path="../dataset/ikea.hdf5",
        dataset_name="ikea",
    )
    sample = ds[0]
    for key, val in sample.items():
        if isinstance(val, np.ndarray):
            print(f"{key:<20} {val.shape}, {val.dtype}")
        else:
            print(f"{key:<20} {val}")

    # Sanity check for transformations
    n_parts = sample["num_parts"]
    pts_gt = sample["pointclouds_gt"]
    pts = sample["pointclouds"]
    pts_per_part = sample["points_per_part"]
    offsets = np.cumsum(pts_per_part)
    for i in range(n_parts):
        if not sample["anchor_parts"][i]:
            st, ed = offsets[i], offsets[i + 1]
            rot, trans = sample["rotations"][i], sample["translations"][i]
            pts_recovered = (pts[st:ed] @ rot.T) + trans
            assert np.allclose(pts_recovered, pts_gt[st:ed], atol=1e-6)
    print("Sanity check passed!")
