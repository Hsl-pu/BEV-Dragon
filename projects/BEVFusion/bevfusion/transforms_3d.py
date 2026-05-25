# modify from https://github.com/mit-han-lab/bevfusion
import warnings
from typing import Any, Dict, Optional, Sequence

import numpy as np
import torch
from mmcv.transforms import BaseTransform
from PIL import Image

from mmdet3d.datasets import GlobalRotScaleTrans
from mmdet3d.registry import TRANSFORMS


@TRANSFORMS.register_module()
class ImageAug3D(BaseTransform):

    def __init__(self, final_dim, resize_lim, bot_pct_lim, rot_lim, rand_flip,
                 is_train):
        self.final_dim = final_dim
        self.resize_lim = resize_lim
        self.bot_pct_lim = bot_pct_lim
        self.rand_flip = rand_flip
        self.rot_lim = rot_lim
        self.is_train = is_train

    def sample_augmentation(self, results):
        H, W = results['ori_shape']
        fH, fW = self.final_dim
        if self.is_train:
            resize = np.random.uniform(*self.resize_lim)
            resize_dims = (int(W * resize), int(H * resize))
            newW, newH = resize_dims
            crop_h = int(
                (1 - np.random.uniform(*self.bot_pct_lim)) * newH) - fH
            crop_w = int(np.random.uniform(0, max(0, newW - fW)))
            crop = (crop_w, crop_h, crop_w + fW, crop_h + fH)
            flip = False
            if self.rand_flip and np.random.choice([0, 1]):
                flip = True
            rotate = np.random.uniform(*self.rot_lim)
        else:
            resize = np.mean(self.resize_lim)
            resize_dims = (int(W * resize), int(H * resize))
            newW, newH = resize_dims
            crop_h = int((1 - np.mean(self.bot_pct_lim)) * newH) - fH
            crop_w = int(max(0, newW - fW) / 2)
            crop = (crop_w, crop_h, crop_w + fW, crop_h + fH)
            flip = False
            rotate = 0
        return resize, resize_dims, crop, flip, rotate

    def img_transform(self, img, rotation, translation, resize, resize_dims,
                      crop, flip, rotate):
        # adjust image
        img = Image.fromarray(img.astype('uint8'), mode='RGB')
        img = img.resize(resize_dims)
        img = img.crop(crop)
        if flip:
            img = img.transpose(method=Image.FLIP_LEFT_RIGHT)
        img = img.rotate(rotate)

        # post-homography transformation
        rotation *= resize
        translation -= torch.Tensor(crop[:2])
        if flip:
            A = torch.Tensor([[-1, 0], [0, 1]])
            b = torch.Tensor([crop[2] - crop[0], 0])
            rotation = A.matmul(rotation)
            translation = A.matmul(translation) + b
        theta = rotate / 180 * np.pi
        A = torch.Tensor([
            [np.cos(theta), np.sin(theta)],
            [-np.sin(theta), np.cos(theta)],
        ])
        b = torch.Tensor([crop[2] - crop[0], crop[3] - crop[1]]) / 2
        b = A.matmul(-b) + b
        rotation = A.matmul(rotation)
        translation = A.matmul(translation) + b

        return img, rotation, translation

    def transform(self, data: Dict[str, Any]) -> Dict[str, Any]:
        imgs = data['img']
        new_imgs = []
        transforms = []
        for img in imgs:
            resize, resize_dims, crop, flip, rotate = self.sample_augmentation(
                data)
            post_rot = torch.eye(2)
            post_tran = torch.zeros(2)
            new_img, rotation, translation = self.img_transform(
                img,
                post_rot,
                post_tran,
                resize=resize,
                resize_dims=resize_dims,
                crop=crop,
                flip=flip,
                rotate=rotate,
            )
            transform = torch.eye(4)
            transform[:2, :2] = rotation
            transform[:2, 3] = translation
            new_imgs.append(np.array(new_img).astype(np.float32))
            transforms.append(transform.numpy())
        data['img'] = new_imgs
        # update the calibration matrices
        data['img_aug_matrix'] = transforms
        return data


@TRANSFORMS.register_module()
class BEVFusionRandomFlip3D:
    """Compared with `RandomFlip3D`, this class directly records the lidar
    augmentation matrix in the `data`."""

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        flip_horizontal = np.random.choice([0, 1])
        flip_vertical = np.random.choice([0, 1])

        rotation = np.eye(3)
        if flip_horizontal:
            rotation = np.array([[1, 0, 0], [0, -1, 0], [0, 0, 1]]) @ rotation
            if 'points' in data:
                data['points'].flip('horizontal')
            if 'gt_bboxes_3d' in data:
                data['gt_bboxes_3d'].flip('horizontal')
            if 'gt_masks_bev' in data:
                data['gt_masks_bev'] = data['gt_masks_bev'][:, :, ::-1].copy()

        if flip_vertical:
            rotation = np.array([[-1, 0, 0], [0, 1, 0], [0, 0, 1]]) @ rotation
            if 'points' in data:
                data['points'].flip('vertical')
            if 'gt_bboxes_3d' in data:
                data['gt_bboxes_3d'].flip('vertical')
            if 'gt_masks_bev' in data:
                data['gt_masks_bev'] = data['gt_masks_bev'][:, ::-1, :].copy()

        if 'lidar_aug_matrix' not in data:
            data['lidar_aug_matrix'] = np.eye(4)
        data['lidar_aug_matrix'][:3, :] = rotation @ data[
            'lidar_aug_matrix'][:3, :]
        return data


@TRANSFORMS.register_module()
class BEVFusionGlobalRotScaleTrans(GlobalRotScaleTrans):
    """Compared with `GlobalRotScaleTrans`, the augmentation order in this
    class is rotation, translation and scaling (RTS)."""

    def transform(self, input_dict: dict) -> dict:
        """Private function to rotate, scale and translate bounding boxes and
        points.

        Args:
            input_dict (dict): Result dict from loading pipeline.

        Returns:
            dict: Results after scaling, 'points', 'pcd_rotation',
            'pcd_scale_factor', 'pcd_trans' and `gt_bboxes_3d` are updated
            in the result dict.
        """
        if 'transformation_3d_flow' not in input_dict:
            input_dict['transformation_3d_flow'] = []

        self._rot_bbox_points(input_dict)

        if 'pcd_scale_factor' not in input_dict:
            self._random_scale(input_dict)
        self._trans_bbox_points(input_dict)
        self._scale_bbox_points(input_dict)

        input_dict['transformation_3d_flow'].extend(['R', 'T', 'S'])

        lidar_augs = np.eye(4)
        lidar_augs[:3, :3] = input_dict['pcd_rotation'].T * input_dict[
            'pcd_scale_factor']
        lidar_augs[:3, 3] = input_dict['pcd_trans'] * \
            input_dict['pcd_scale_factor']

        if 'lidar_aug_matrix' not in input_dict:
            input_dict['lidar_aug_matrix'] = np.eye(4)
        input_dict[
            'lidar_aug_matrix'] = lidar_augs @ input_dict['lidar_aug_matrix']

        return input_dict


@TRANSFORMS.register_module()
class GridMask(BaseTransform):

    def __init__(
        self,
        use_h,
        use_w,
        max_epoch,
        rotate=1,
        offset=False,
        ratio=0.5,
        mode=0,
        prob=1.0,
        fixed_prob=False,
    ):
        self.use_h = use_h
        self.use_w = use_w
        self.rotate = rotate
        self.offset = offset
        self.ratio = ratio
        self.mode = mode
        self.st_prob = prob
        self.prob = prob
        self.epoch = None
        self.max_epoch = max_epoch
        self.fixed_prob = fixed_prob

    def set_epoch(self, epoch):
        self.epoch = epoch
        if not self.fixed_prob:
            self.set_prob(self.epoch, self.max_epoch)

    def set_prob(self, epoch, max_epoch):
        self.prob = self.st_prob * self.epoch / self.max_epoch

    def transform(self, results):
        if np.random.rand() > self.prob:
            return results
        imgs = results['img']
        h = imgs[0].shape[0]
        w = imgs[0].shape[1]
        self.d1 = 2
        self.d2 = min(h, w)
        hh = int(1.5 * h)
        ww = int(1.5 * w)
        d = np.random.randint(self.d1, self.d2)
        if self.ratio == 1:
            self.length = np.random.randint(1, d)
        else:
            self.length = min(max(int(d * self.ratio + 0.5), 1), d - 1)
        mask = np.ones((hh, ww), np.float32)
        st_h = np.random.randint(d)
        st_w = np.random.randint(d)
        if self.use_h:
            for i in range(hh // d):
                s = d * i + st_h
                t = min(s + self.length, hh)
                mask[s:t, :] *= 0
        if self.use_w:
            for i in range(ww // d):
                s = d * i + st_w
                t = min(s + self.length, ww)
                mask[:, s:t] *= 0

        r = np.random.randint(self.rotate)
        mask = Image.fromarray(np.uint8(mask))
        mask = mask.rotate(r)
        mask = np.asarray(mask)
        mask = mask[(hh - h) // 2:(hh - h) // 2 + h,
                    (ww - w) // 2:(ww - w) // 2 + w]

        mask = mask.astype(np.float32)
        mask = mask[:, :, None]
        if self.mode == 1:
            mask = 1 - mask

        # mask = mask.expand_as(imgs[0])
        if self.offset:
            offset = torch.from_numpy(2 * (np.random.rand(h, w) - 0.5)).float()
            offset = (1 - mask) * offset
            imgs = [x * mask + offset for x in imgs]
        else:
            imgs = [x * mask for x in imgs]

        results.update(img=imgs)
        return results


@TRANSFORMS.register_module()
class ProjectPointsToMultiViewDepth(BaseTransform):
    """Project LiDAR points onto multi-view images as RGB-D images.

    The transform follows the BEVFusion pipeline keys and writes the projected
    sparse depth back into ``results['img']`` as the normalized fourth channel
    so the official ``Pack3DDetInputs`` -> ``Det3DDataPreprocessor`` ->
    ``BEVFusion`` path can keep using ``img``/``imgs`` without extra input
    fields.

    Args:
        num_views (int): Number of camera views. Defaults to 6
            (for nuScenes).
        depth_min (float): Minimum valid depth value. Points with depth
            below this are ignored. Defaults to 0.0.
        depth_max (float): Maximum valid depth value. Points with depth
            above this are ignored. Defaults to 80.0.
        downsample (int): Accepted for config compatibility. The RGB-D output
            keeps the same spatial size as ``results['img']``.
    """

    def __init__(self,
                 num_views: int = 6,
                 depth_min: float = 0.0,
                 depth_max: float = 80.0,
                 downsample: int = 1,
                 num_cams: Optional[int] = None,
                 min_depth: Optional[float] = None,
                 max_depth: Optional[float] = None,
                 downsample_factor: Optional[int] = None,
                 grid_config: Optional[dict] = None,
                 dbound: Optional[Sequence[float]] = None,
                 depth_bound: Optional[Sequence[float]] = None,
                 image_size: Optional[Sequence[int]] = None,
                 input_size: Optional[Sequence[int]] = None,
                 feat_size: Optional[Sequence[int]] = None,
                 feature_size: Optional[Sequence[int]] = None,
                 point_cloud_range: Optional[Sequence[float]] = None,
                 output_key: Optional[str] = None,
                 key: Optional[str] = None,
                 with_depth: Optional[bool] = None,
                 **kwargs):
        if num_cams is not None:
            if num_views != num_cams:
                warnings.warn(
                    '`num_cams` is an alias of `num_views`; using '
                    f'num_cams={num_cams} over num_views={num_views}.',
                    UserWarning)
            num_views = num_cams

        depth_cfg = None
        if grid_config is not None and 'depth' in grid_config:
            depth_cfg = grid_config['depth']
        if depth_bound is not None:
            depth_cfg = depth_bound
        if dbound is not None:
            depth_cfg = dbound
        if depth_cfg is not None:
            if len(depth_cfg) < 2:
                raise ValueError('Depth bound must contain at least min/max.')
            depth_min = float(depth_cfg[0])
            depth_max = float(depth_cfg[1])

        if min_depth is not None:
            depth_min = min_depth
        if max_depth is not None:
            depth_max = max_depth

        if downsample_factor is not None:
            if downsample != 1 and downsample != downsample_factor:
                warnings.warn(
                    '`downsample_factor` is an alias of `downsample`; using '
                    f'downsample_factor={downsample_factor} over '
                    f'downsample={downsample}.',
                    UserWarning)
            downsample = downsample_factor

        if input_size is not None:
            image_size = input_size
        if feature_size is not None:
            feat_size = feature_size

        if key is not None and key != 'img':
            warnings.warn(
                '`ProjectPointsToMultiViewDepth` follows the BEVFusion '
                'pipeline and reads images from `results["img"]`; the '
                f'provided key={key!r} is ignored.',
                UserWarning)
        if output_key is not None and output_key != 'img':
            warnings.warn(
                '`ProjectPointsToMultiViewDepth` writes RGB-D images back to '
                '`results["img"]` so Pack3DDetInputs can handle them; the '
                f'provided output_key={output_key!r} is ignored.',
                UserWarning)
        if kwargs:
            warnings.warn(
                'Unused ProjectPointsToMultiViewDepth config arguments: '
                f'{sorted(kwargs.keys())}. They are kept out of the transform '
                'logic because BEVFusion does not consume them here.',
                UserWarning)

        self.num_views = num_views
        self.depth_min = float(depth_min)
        self.depth_max = float(depth_max)
        if self.depth_max <= self.depth_min:
            raise ValueError('`depth_max` must be larger than `depth_min`.')
        self.downsample = downsample
        self.image_size = tuple(image_size) if image_size is not None else None
        self.feat_size = tuple(feat_size) if feat_size is not None else None
        self.point_cloud_range = point_cloud_range
        self.output_key = 'img'
        self.with_depth = True if with_depth is None else bool(with_depth)
        self._warned_view_mismatch = False

    @staticmethod
    def _to_numpy(data: Any) -> np.ndarray:
        if isinstance(data, torch.Tensor):
            return data.detach().cpu().numpy()
        return np.asarray(data)

    @staticmethod
    def _as_4x4(matrix: Any, name: str) -> np.ndarray:
        matrix = ProjectPointsToMultiViewDepth._to_numpy(matrix).astype(
            np.float32)
        if matrix.shape == (4, 4):
            return matrix

        padded = np.eye(4, dtype=np.float32)
        if matrix.shape == (3, 3):
            padded[:3, :3] = matrix
        elif matrix.shape == (3, 4):
            padded[:3, :4] = matrix
        else:
            raise ValueError(f'`{name}` must be 3x3, 3x4 or 4x4, but got '
                             f'{matrix.shape}.')
        return padded

    def _get_points(self, points_data: Any) -> np.ndarray:
        if hasattr(points_data, 'tensor'):
            points_data = points_data.tensor
        points = self._to_numpy(points_data).astype(np.float32)
        if points.ndim != 2 or points.shape[1] < 3:
            raise ValueError('`results["points"]` must have shape (N, >=3).')
        return points

    def _get_view_matrix(self, results: Dict[str, Any], key: str,
                         view_idx: int) -> Optional[np.ndarray]:
        if key not in results:
            return None
        value = self._to_numpy(results[key])
        if value.ndim == 2:
            return self._as_4x4(value, key)
        return self._as_4x4(value[view_idx], key)

    def _get_lidar_aug_matrix(self, results: Dict[str, Any]) -> np.ndarray:
        if 'lidar_aug_matrix' not in results:
            return np.eye(4, dtype=np.float32)
        return self._as_4x4(results['lidar_aug_matrix'], 'lidar_aug_matrix')

    def _get_lidar2img(self, results: Dict[str, Any],
                       view_idx: int) -> np.ndarray:
        lidar2img = self._get_view_matrix(results, 'lidar2img', view_idx)
        if lidar2img is not None:
            return lidar2img

        lidar2cam = self._get_view_matrix(results, 'lidar2cam', view_idx)
        cam2img = self._get_view_matrix(results, 'cam2img', view_idx)
        if lidar2cam is None or cam2img is None:
            raise KeyError(
                '`ProjectPointsToMultiViewDepth` requires `lidar2img`, or '
                'both `lidar2cam` and `cam2img` in results.')
        return cam2img @ lidar2cam

    def _project_single_view(
        self,
        points: np.ndarray,
        lidar2img: np.ndarray,
        img_shape: tuple,
        lidar2cam: Optional[np.ndarray] = None,
        img_aug_matrix: Optional[np.ndarray] = None,
        lidar_aug_matrix: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Project LiDAR points onto a single camera view and produce a
        sparse depth image.

        Args:
            points (np.ndarray): LiDAR points of shape (N, C), where the
                first 3 columns are (x, y, z) in LiDAR coordinates.
            lidar2img (np.ndarray): 4x4 projection matrix.
            img_shape (tuple): (H, W) of the target image.
            lidar2cam (np.ndarray, optional): 4x4 LiDAR-to-camera matrix for
                getting camera-frame z as depth.
            img_aug_matrix (np.ndarray, optional): 4x4 image augmentation
                matrix from the official BEVFusion pipeline.
            lidar_aug_matrix (np.ndarray, optional): 4x4 LiDAR augmentation
                matrix. It is inverted before projection when present.

        Returns:
            np.ndarray: Sparse depth image of shape (H, W), dtype
                float32.
        """
        H, W = img_shape[:2]
        if points.shape[0] == 0:
            return np.zeros((H, W), dtype=np.float32)

        pts_xyz = points[:, :3]
        if lidar_aug_matrix is not None:
            pts_homo = np.concatenate(
                [pts_xyz, np.ones((pts_xyz.shape[0], 1), dtype=np.float32)],
                axis=1)
            pts_xyz = (pts_homo @ np.linalg.inv(lidar_aug_matrix).T)[:, :3]

        pts_homo = np.concatenate(
            [pts_xyz, np.ones((pts_xyz.shape[0], 1), dtype=np.float32)],
            axis=1)
        pts_img = pts_homo @ lidar2img.T
        if lidar2cam is not None:
            pts_cam = pts_homo @ lidar2cam.T
            depths = pts_cam[:, 2]
        else:
            depths = pts_img[:, 2]

        proj_z = pts_img[:, 2]
        valid = ((depths > self.depth_min) & (depths <= self.depth_max)
                 & (proj_z > 1e-5) & np.isfinite(depths)
                 & np.isfinite(proj_z))
        if not np.any(valid):
            return np.zeros((H, W), dtype=np.float32)

        depths = depths[valid]
        pts_img = pts_img[valid]
        u = pts_img[:, 0] / pts_img[:, 2]
        v = pts_img[:, 1] / pts_img[:, 2]

        coords = np.stack([u, v, depths], axis=1)
        if img_aug_matrix is not None:
            coords = coords @ img_aug_matrix[:3, :3].T
            coords += img_aug_matrix[:3, 3]

        u = coords[:, 0]
        v = coords[:, 1]
        valid_uv = ((u >= 0) & (u < W) & (v >= 0) & (v < H)
                    & np.isfinite(u) & np.isfinite(v))
        if not np.any(valid_uv):
            return np.zeros((H, W), dtype=np.float32)

        depths = depths[valid_uv]
        u = u[valid_uv].astype(np.int64)
        v = v[valid_uv].astype(np.int64)

        depth_map_initialized = np.full((H, W), np.inf, dtype=np.float32)
        np.minimum.at(depth_map_initialized, (v, u), depths)
        depth_map = np.where(
            np.isinf(depth_map_initialized), 0.0, depth_map_initialized)
        return depth_map.astype(np.float32)

    def transform(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """Apply the projection and depth concatenation.

        Args:
            results (dict): Result dict from the loading pipeline. Must
                contain:
                - 'img': list of np.ndarray, each of shape (H, W, 3)
                  (after ImageAug3D).
                - 'points': LiDAR points (e.g., BasePoints or np.ndarray).
                - 'lidar2img', or both 'lidar2cam' and 'cam2img'.
                - 'img_aug_matrix' when ImageAug3D is used.

        Returns:
            dict: Updated result dict with ``img`` now containing
            4-channel images (list of np.ndarray of shape (H, W, 4)).
        """
        if not self.with_depth:
            return results

        imgs = results['img']
        if not isinstance(imgs, list):
            raise TypeError('`results["img"]` must be a list of multi-view '
                            'images before Pack3DDetInputs.')
        points_np = self._get_points(results['points'])
        num_views = len(imgs)
        if self.num_views is not None and num_views != self.num_views:
            if not self._warned_view_mismatch:
                warnings.warn(
                    f'Configured num_views={self.num_views}, but results '
                    f'contains {num_views} images. Using the actual image '
                    'count from `results["img"]`.',
                    UserWarning)
                self._warned_view_mismatch = True

        lidar_aug_matrix = self._get_lidar_aug_matrix(results)
        new_imgs = []

        for i in range(num_views):
            img = imgs[i]
            H, W = img.shape[:2]
            if img.shape[-1] < 3:
                raise ValueError('Each image in `results["img"]` must have '
                                 'at least 3 channels.')

            lidar2img = self._get_lidar2img(results, i)
            lidar2cam = self._get_view_matrix(results, 'lidar2cam', i)
            img_aug_matrix = self._get_view_matrix(results, 'img_aug_matrix',
                                                   i)
            if img_aug_matrix is None:
                img_aug_matrix = np.eye(4, dtype=np.float32)

            depth = self._project_single_view(
                points_np,
                lidar2img,
                (H, W),
                lidar2cam=lidar2cam,
                img_aug_matrix=img_aug_matrix,
                lidar_aug_matrix=lidar_aug_matrix)
            depth = np.clip(depth / self.depth_max, 0.0, 1.0)
            depth = depth[..., np.newaxis]
            rgbd = np.concatenate([img[..., :3], depth], axis=-1)
            new_imgs.append(rgbd.astype(np.float32))

        results[self.output_key] = new_imgs
        return results
