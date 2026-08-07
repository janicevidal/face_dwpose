import shutil
from pathlib import Path

def copy_and_rename_images(src_folder, dst_folder, start=0, padding=None):
    """
    将 src_folder 中所有 .png 文件按文件名排序后，
    复制到 dst_folder，并重命名为从 start 开始的连续数字编号（左补零）。
    若未指定 padding，则根据文件数量自动计算位数（至少5位）。
    """
    src = Path(src_folder).resolve()
    dst = Path(dst_folder).resolve()

    if not src.exists() or not src.is_dir():
        print(f"❌ 源文件夹不存在或不是目录: {src}")
        return

    # 收集所有 .png 文件（兼容大小写）
    image_files = list(src.glob("*.png")) + list(src.glob("*.PNG"))
    if not image_files:
        print("⚠️ 源文件夹中未找到任何 .png 或 .PNG 文件。")
        return

    # 按文件名排序
    image_files.sort(key=lambda p: p.name)

    total = len(image_files)
    if padding is None:
        padding = max(5, len(str(total - 1 + start)))
    print(f"📁 找到 {total} 个图像文件，将使用 {padding} 位数字编号。")

    # 创建目标文件夹
    dst.mkdir(parents=True, exist_ok=True)

    copied_count = 0
    for idx, src_file in enumerate(image_files, start=start):
        new_name = f"{idx:0{padding}d}.png"
        dst_file = dst / new_name

        try:
            shutil.copy2(src_file, dst_file)  # copy2 保留元数据
            print(f"✅ 复制并重命名: {src_file.name} -> {dst_file}")
            copied_count += 1
        except Exception as e:
            print(f"❌ 失败 {src_file.name}: {e}")

    print(f"\n🎯 完成！共复制 {copied_count} 个文件到 {dst}")

if __name__ == "__main__":
    import sys

    # 默认值
    DEFAULT_SRC = "/data/xiaoshuai/human_matting/dataset/FHIBE/images"
    DEFAULT_DST = "/data/xiaoshuai/human_matting/dataset/FHIBE/renamed_images"

    # 支持命令行参数：python copy_and_rename.py [源文件夹] [目标文件夹] [起始编号] [位数]
    src_folder = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_SRC
    dst_folder = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_DST
    start = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    padding = int(sys.argv[4]) if len(sys.argv) > 4 else None

    copy_and_rename_images(src_folder, dst_folder, start, padding)