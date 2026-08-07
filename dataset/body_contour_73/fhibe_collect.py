import shutil
from pathlib import Path

def collect_main_images_with_parent_prefix(source_root, output_dir):
    """
    遍历 source_root 下的所有子目录（第二层），
    复制其中的 main_{子目录名}.png 到 output_dir，
    目标文件名添加父级目录名作为前缀。
    """
    source_root = Path(source_root).resolve()
    output_dir = Path(output_dir).resolve()

    if not source_root.exists():
        print(f"❌ 源路径不存在: {source_root}")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    copied_count = 0

    # 只遍历第二层子目录（顶层 UUID 下的直接子目录）
    # 使用 rglob 遍历所有目录，但只处理深度为2的目录（相对于 source_root）
    # 更稳妥：遍历顶层目录，再遍历其子目录
    for top_dir in source_root.iterdir():
        if not top_dir.is_dir():
            continue
        # 顶层目录名（UUID）
        top_name = top_dir.name
        # 遍历顶层目录下的所有子目录
        for sub_dir in top_dir.iterdir():
            if not sub_dir.is_dir():
                continue
            sub_name = sub_dir.name
            # 预期文件名
            expected_filename = f"main_{sub_name}.png"
            src_file = sub_dir / expected_filename
            if src_file.is_file():
                # 构造新文件名：顶层UUID_原文件名
                new_filename = f"{top_name}_{expected_filename}"
                dst_file = output_dir / new_filename
                try:
                    shutil.copy2(src_file, dst_file)
                    copied_count += 1
                    print(f"✅ 复制: {src_file} -> {dst_file}")
                except Exception as e:
                    print(f"❌ 复制失败 {src_file}: {e}")
            # else: 忽略不存在的文件

    print(f"\n🎯 完成！共复制 {copied_count} 个文件到 {output_dir}")

if __name__ == "__main__":
    
    SOURCE = "/data/xiaoshuai/human_matting/dataset/FHIBE/fhibe.20250716.u.gT5_rFTA_downsampled_public/data/raw/fhibe_downsampled/"
    OUTPUT = "/data/xiaoshuai/human_matting/dataset/FHIBE/images"

    collect_main_images_with_parent_prefix(SOURCE, OUTPUT)