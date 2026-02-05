import zipfile
import os
from tqdm import tqdm


def unzip_file(zip_src, dst_dir):
    """
    解压zip文件到指定目录，并显示进度条
    :param zip_src: zip文件的路径 (例如 'trec06c.zip')
    :param dst_dir: 解压的目标目录 (例如 '.')
    """
    # 1. 检查文件是否存在
    if not os.path.exists(zip_src):
        print(f"❌ 错误：找不到文件 {zip_src}，请确认文件名或路径是否正确。")
        return

    print(f"🚀 开始解压 {zip_src} ...")

    try:
        with zipfile.ZipFile(zip_src, 'r') as zf:
            # 获取压缩包内所有文件的列表
            file_list = zf.namelist()

            # 使用 tqdm 显示进度条
            for file in tqdm(file_list, desc="解压进度", unit="文件"):
                # 解压单个文件到目标目录
                zf.extract(file, dst_dir)

        print(f"\n✅ 解压完成！文件已保存在: {os.path.abspath(dst_dir)}")

    except Exception as e:
        print(f"\n❌ 解压过程中发生错误: {e}")


if __name__ == '__main__':
    # 获取当前脚本所在的目录
    current_dir = os.path.dirname(os.path.abspath(__file__))

    # 设置工作目录为当前脚本所在目录
    os.chdir(current_dir)

    # === 配置 ===
    zip_filename = 'trec06c.zip'  # 你的压缩包名字
    extract_to = '.'  # 解压到当前文件夹 (会生成 trec06c 文件夹)
    # ============

    unzip_file(zip_filename, extract_to)