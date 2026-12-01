from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from .config import MODES, AlignConfig


def build_parser() -> argparse.ArgumentParser:
    d = AlignConfig()
    p = argparse.ArgumentParser(
        prog="stackreg",
        description="连续切片空间组学数据（.h5ad）的自动配准。切片按文件名开头的数字排序。",
    )
    p.add_argument("input", help="包含 .h5ad 切片的文件夹")
    p.add_argument("-o", "--output", help="输出文件夹（默认：<input>_stackreg）")
    p.add_argument("--mode", choices=MODES, default=d.mode,
                   help="线性变换类型：rigid=旋转+平移，similarity=再加统一缩放，affine=仿射（默认 rigid）")
    p.add_argument("--nonrigid", action="store_true", help="在线性配准后做非刚性微调（校正组织局部形变）")
    p.add_argument("--nonrigid-smooth", type=float, default=d.nonrigid_smooth, help="非刚性形变场平滑度（像素）")
    p.add_argument("--flip", action="store_true", help="允许检测镜像翻转的切片")
    p.add_argument("--reference", type=int, default=None, help="参考切片序号（默认自动选择）")
    p.add_argument("--max-rotation", type=float, default=d.max_rotation, help="旋转搜索范围 ±度数（默认 180）")
    p.add_argument("--angle-step", type=float, default=d.angle_step, help="粗搜索角度步长（度）")
    p.add_argument("--neighbors", type=int, default=d.n_neighbors, help="配准目标融合的已配准相邻切片数")
    p.add_argument("--n-components", type=int, default=d.n_components, help="用于匹配的 PCA 通道数")
    p.add_argument("--mask-weight", type=float, default=d.mask_weight, help="组织轮廓重叠 vs 分子相似度的权重 (0-1)")
    p.add_argument("--bin-size", type=float, default=None, help="栅格化像素尺寸（坐标单位，默认自动估计）")
    p.add_argument("--spatial-key", default=d.spatial_key, help="输入坐标所在的 obsm 键（默认 spatial）")
    p.add_argument("--z-positions", metavar="CSV",
                   help="切片 Z 位置表（两列：序号或文件名, z）；默认取文件名末尾的编号，缺失时插值")
    p.add_argument("--z-from-index", action="store_true", help="忽略文件名中的编号，按等间距序号作为 Z 位置")
    p.add_argument("--z-spacing", type=float, default=d.z_spacing,
                   help="每个 Z 编号对应的 x/y 坐标单位数（用于导出 3D 坐标，默认 1）")
    p.add_argument("--exclude", default="", help="不作为配准目标的切片序号，逗号分隔（如破损切片：14,15）")
    p.add_argument("--no-auto-damaged", action="store_true", help="不自动检测破损切片")
    p.add_argument("--no-cache", action="store_true", help="不使用/不写入特征图缓存")
    p.add_argument("--out-key", default="spatial_aligned", help="写入配准后坐标的 obsm 键")
    p.add_argument("--no-h5ad", action="store_true", help="只输出变换矩阵和质控图，不写 h5ad")
    p.add_argument("--no-report", action="store_true", help="不生成质控图")
    g = p.add_argument_group("3D 数据导出（写到 <output>/export3d）")
    g.add_argument("--export-ions", default="", help="要导出的 m/z 或特征名，逗号分隔（取最接近的 m/z）")
    g.add_argument("--export-top", type=int, default=0, help="另外导出方差最大的前 N 个特征")
    g.add_argument("--volume", action="store_true", help="导出离子体数据 OME-TIFF（每张切片一层）")
    g.add_argument("--pointcloud", action="store_true", help="导出点云 points.csv（含所选离子强度）和 points.ply")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    from .export import export_result
    from .features import build_features
    from .io import discover_slices, read_z_table
    from .pipeline import align_stack
    from .project import load_or_build_features

    inp = Path(args.input)
    paths = discover_slices(inp)
    print(f"找到 {len(paths)} 张切片：{paths[0].name} … {paths[-1].name}")
    z = None
    if args.z_positions:
        z = read_z_table(args.z_positions, paths).tolist()
    elif args.z_from_index:
        z = list(range(len(paths)))
    cfg = AlignConfig(
        spatial_key=args.spatial_key, n_components=args.n_components, bin_size=args.bin_size,
        mode=args.mode, allow_flip=args.flip, max_rotation=args.max_rotation, angle_step=args.angle_step,
        mask_weight=args.mask_weight, n_neighbors=args.neighbors, reference=args.reference,
        nonrigid=args.nonrigid, nonrigid_smooth=args.nonrigid_smooth, z_positions=z, z_spacing=args.z_spacing,
        exclude=[int(s) for s in args.exclude.replace("，", ",").split(",") if s.strip()],
        auto_damaged=not args.no_auto_damaged,
    )
    out = Path(args.output) if args.output else inp.with_name(inp.name + "_stackreg")
    t0 = time.time()

    def log(stage):
        def f(frac, msg):
            print(f"[{time.time() - t0:7.1f}s] {stage} {frac * 100:5.1f}%  {msg}", flush=True)
        return f

    fs = (build_features if args.no_cache else load_or_build_features)(paths, cfg, log("特征"))
    res = align_stack(fs, cfg, log("配准"))
    if res.damaged:
        print(f"疑似破损切片（未作为配准目标）：{sorted(res.damaged)}")
    export_result(res, out, write_h5ad=not args.no_h5ad, key=args.out_key,
                  write_report=not args.no_report, progress=log("导出"))

    ions = [s.strip() for s in args.export_ions.replace("，", ",").split(",") if s.strip()]
    if args.volume or args.pointcloud:
        from .export3d import export_3d
        from .ions import IonStore

        store = IonStore.open_or_build(paths, cfg.spatial_key, log("离子索引")) if ions or args.export_top else None
        export_3d(res, out / "export3d", store, ions, args.export_top, volume=args.volume,
                  points_csv=args.pointcloud, ply=args.pointcloud, progress=log("3D 导出"))
    print(f"完成，用时 {time.time() - t0:.0f} 秒。结果在 {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
